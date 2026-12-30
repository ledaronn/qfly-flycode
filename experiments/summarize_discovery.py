"""Audit discovery, successful replay provenance and heldout performance."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import execute,ACTIONS
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .discovery_reinforcement import make_world,VARIANTS


def main():
    root=Path('data/runs/discovery-reinforcement')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'));p=report['protocol']
    assert sha256_file(root/'source_live_state.npz')==p['source_sha256']
    totals={v:{phase:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS}
               for phase in ('training','before','after','after_zero','after_wrong')} for v in VARIANTS}
    timeouts={v:0 for v in VARIANTS};replay_steps={v:0 for v in VARIANTS};sequences={};anchors=[]
    matched_live={k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS}
    for run in report['runs']:
        seed=run['seed'];variant=run['variant'];folder=root/f'seed-{seed}'/variant
        assert run['updates']-run['initial_updates']==p['training_per_seed']
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:assert np.isfinite(archive['readout']).all()
        training=[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
        for row in training:
            assert len(row['trace'])==len(row['program'])
            prefix=[]
            for token,state in zip(row['program'],row['trace']):
                activity=np.array(state['activity'])
                assert activity.shape==(8,) and np.isfinite(activity).all() and np.all((activity>=0)&(activity<=1))
                assert ACTIONS[state['action']]==token
                world=make_world(variant,17);world.program=prefix.copy()
                np.testing.assert_array_equal(world.action_mask(),state['mask'])
                assert state['mask'][state['action']]
                prefix.append(token)
        replays=json.loads((folder/'replay.json').read_text(encoding='utf-8'))
        assert len(replays)==run['extra_optimizer_steps']
        if variant!='expression_replay':assert not replays
        for replay in replays:
            assert replay['source_episode']<=replay['at_episode'] and replay['at_episode']%4==0
            source=training[replay['source_episode']-1]
            assert source['success'] and source['task']==replay['task']
            latest=max(row['episode'] for row in training[:replay['at_episode']] if row['task']==replay['task'] and row['success'])
            assert latest==replay['source_episode']
            assert 0<=replay['weight_step_norm']<=.1+1e-12
            assert replay['after_log_probability']>=replay['before_log_probability']-1e-10
        replay_steps[variant]+=len(replays)
        bank_anchors=json.loads((folder/'anchors.json').read_text(encoding='utf-8'))
        for kind,anchor in bank_anchors.items():
            source=training[anchor['episode']-1]
            assert source['success'] and source['task']==kind and source['trace']==anchor['trace']
            anchors.append(dict(seed=seed,variant=variant,task=kind,
                                first_success_episode=anchor['episode'],
                                immediate_logp_change=anchor['logp_after_reward']-anchor['logp_before_reward'],
                                final_logp_change=anchor['final_logp']-anchor['logp_after_reward']))
        for phase,expected in [('training',p['training_per_seed']),('before',24),('after',48),('after_zero',24),('after_wrong',24)]:
            rows=training if phase=='training' else json.loads((folder/(phase+'.json')).read_text(encoding='utf-8'))
            assert len(rows)==expected and all(sum(r['task']==k for r in rows)==expected//4 for k in ARITHMETIC_KINDS)
            if variant=='expression_replay' and phase=='after':
                for row in rows[:24]:
                    matched_live[row['task']]['attempts']+=1
                    matched_live[row['task']]['successes']+=int(row['hidden_success'])
            sequences[(seed,variant,phase)]=[(r['task'],r['examples']) for r in rows]
            for row in rows:
                assert all(y==target_for(row['task'],x) for x,y in row['examples'])
                item=totals[variant][phase][row['task']];item['attempts']+=1
                if phase=='training':success=row['success']
                else:
                    success=row['hidden_success']
                    if row['hidden_status']!='timeout':
                        if len(row['program'])==16 and row['program'][-1]!='STOP':expected_success=False
                        else:
                            values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                            expected_success=all(v['status']=='ok' and v['output']==target_for(row['task'],x)
                                                 for v,x in zip(values,MIXED_SPLITS['heldout'][2]))
                        assert expected_success==success
                item['successes']+=int(success)
                timeouts[variant]+=int(row['status']=='timeout' or row.get('hidden_status')=='timeout')
    for seed in p['seeds']:
        for phase in ('training','before','after','after_zero','after_wrong'):
            assert all(sequences[(seed,v,phase)]==sequences[(seed,'free',phase)] for v in VARIANTS)
        for v in VARIANTS:
            assert all(sequences[(seed,v,phase)]==sequences[(seed,v,'after')][:24] for phase in ('after_zero','after_wrong'))
    candidate=totals['expression_replay'];comparison=totals['expression']
    new=ARITHMETIC_KINDS[1:]
    threshold=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.25 for k in new)
    beats=sum(candidate['after'][k]['successes'] for k in new)>sum(comparison['after'][k]['successes'] for k in new)
    live=sum(candidate['after'][k]['successes'] for k in new)/sum(candidate['after'][k]['attempts'] for k in new)
    controls=all(live>sum(candidate[phase][k]['successes'] for k in new)/sum(candidate[phase][k]['attempts'] for k in new)
                 for phase in ('after_zero','after_wrong'))
    retained=candidate['after']['identity']['successes']>=comparison['after']['identity']['successes']
    gate=bool(threshold and beats and controls and retained and timeouts['expression_replay']<=timeouts['expression'])
    result=dict(status='audited',source_sha256=p['source_sha256'],totals=totals,anchors=anchors,
                replay_steps=replay_steps,timeouts=timeouts,matched_live_control=matched_live,candidate_gate_passed=gate,
                components=dict(new_task_threshold=threshold,replay_beats_expression=beats,
                                neural_controls_below_live=controls,identity_retained=retained),automatic_promotion=False)
    out=Path('data/analysis');(out/'discovery_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Program keşfi ve kendi başarısından öğrenme','',
           'Üç seed (7,11,23), aynı kullanıcı kaydının kopyası; koşul başına 256 eğitim, önce 24 ve sonra 48 değerlendirme, sonrasında 24 sıfır-sinyal ve 24 yanlış-örnek kontrolü. Çözümler enjekte edilmedi; gizli testler eğitimi etkilemedi.','',
           '## Eğitimde doğru program keşfi','',
           '| Koşul | identity /192 | artırma /192 | azaltma /192 | iki kat /192 | Ek öz-pekiştirme adımı |',
           '|---|---:|---:|---:|---:|---:|']
    for v in VARIANTS:
        counts=totals[v]['training']
        lines.append(f"| {v} | {counts['identity']['successes']} | {counts['increment']['successes']} | {counts['decrement']['successes']} | {counts['double']['successes']} | {replay_steps[v]} |")
    lines+=['','## Eğitim sonrası bütün gizli testlerden geçen programlar','',
            '| Koşul | identity /36 | artırma /36 | azaltma /36 | iki kat /36 |',
            '|---|---:|---:|---:|---:|']
    for v in VARIANTS:
        counts=totals[v]['after']
        lines.append(f"| {v} | {counts['identity']['successes']} | {counts['increment']['successes']} | {counts['decrement']['successes']} | {counts['double']['successes']} |")
    lines+=['','## Öz-pekiştirme kontrolleri','',
            '| Kontrol | identity /18 | artırma /18 | azaltma /18 | iki kat /18 |',
            '|---|---:|---:|---:|---:|']
    for phase in ('after_matched','after_zero','after_wrong'):
        counts=matched_live if phase=='after_matched' else candidate[phase]
        lines.append(f"| {phase} | {counts['identity']['successes']} | {counts['increment']['successes']} | {counts['decrement']['successes']} | {counts['double']['successes']} |")
    lines+=['',f"Önceden yazılan %25 yeni görev eşiği ve kontrol koşulları: {'geçti' if gate else 'geçmedi'}. Otomatik model değişimi yapılmadı.",
            f"Timeout toplamları: {timeouts}.",'',
            '`after_matched`, her seed için son değerlendirmenin ilk 24 programıdır; sıfır/yanlış örnek kontrolleriyle aynı görev ve girdi sırasını kullanır. Tam değerlendirme ve eşlenmiş alt küme ayrı gösterilir.',
            f"Azaltma başarısı {candidate['after']['decrement']['successes']}/36. Identity, ifade koşulunda {comparison['after']['identity']['successes']}/36, öz-pekiştirmede {candidate['after']['identity']['successes']}/36. Eşlenmiş yeni görevlerde canlı sinyal {sum(matched_live[k]['successes'] for k in new)}/54, sıfır sinyal {sum(candidate['after_zero'][k]['successes'] for k in new)}/54, yanlış örnek {sum(candidate['after_wrong'][k]['successes'] for k in new)}/54. Bunlar üç seed’li sınırlı ölçümlerdir; güvenilir aritmetik beceri iddiası değildir.",'',
            '## Nasıl yorumlanmalı?','',
            '- İfade müfredatı tek değer veya tek ikili ifadeyle arama alanını daraltır. OUTPUT/STOP gerektiğinde tek seçenektir; bu sözdizimi desteği öğrenilmiş başarı değildir. Geçerli ifade hâlâ göreve yanlış cevap verebilir.',
            '- Öz-pekiştirme, yalnız ajanın kendisinin üretip eğitim testlerinden geçirdiği programların nöral izlerini kullanır. Görev adları yalnız replay bankasını dengelemek içindir; politikaya verilmez. Mevcut ödül gradyanına ek, off-policy çapraz entropi adımıdır.',
            '- Yeniden kullanılan izde olasılığın artması, yeni girdilerde doğru program üretiminin kanıtı değildir. İlk başarılı izlerin ödül öncesi/sonrası ve deney sonu log-olasılıkları JSON özetinde yer alır. Tek bir başarıdan sonra sınırlı değerlendirmede başarı olmaması, tek başına unutma değildir.',
            '- Bütün koşullar önceki deneysel göreli kodlama/yumuşak çıkış/36 ms bekleme sinyalini kullanır; bunlar mevcut canlı modelde açılmış değildir. Bu karşılaştırma insan öğreticiliği veya connectome iç plastisitesi deneyi değildir.',
            '- `endpoint.npz` dosyaları araştırma adaylarının ağırlık kaydıdır; canlı oturumun tam geri yükleme dosyası değildir. Yeniden değerlendirmede aynı world ve nöral sinyal adaptörleri gereklidir.',
            '- Program bütçeleri eşittir; ifade programları 3–5 komut olduğundan nöral hesaplama ve süre bütçeleri eşit değildir. Örnek/test sıraları eşlenmiştir; ek öz-pekiştirme adımları ayrı sayılır.',
            '- Başarısız koşullar tutulur. Yeni görev eşiği geçmiyorsa daha fazla keşif veya replay tek başına çözüm olarak sunulmaz.','',
            '## Denetim','',
            'Kaynak hash, görev/örnek sıraları, nöral iz/maskeler, replay kaynağının gerçekten başarılı olması, güncelleme sınırları, sonlu ağırlıklar ve gizli başarılar tekrar kontrol edildi.',
            'Toplam 2304 eğitim ve 1080 değerlendirme. Deney adayları kullanıcı modeline aktarılmadı.',
            f"Kaynak SHA-256: `{p['source_sha256']}`.",
            'Ham kayıtlar: `data/runs/discovery-reinforcement/`.']
    (out/'discovery_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(gate=gate,totals=totals,replay_steps=replay_steps),indent=2))


if __name__=='__main__':main()
