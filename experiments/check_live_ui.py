"""Manual-invocation browser verification against an already running local lab."""

import json
import argparse
from pathlib import Path
import time

from playwright.sync_api import sync_playwright


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:8765")
    parser.add_argument("--output",type=Path,default=Path("data/analysis/live-ui"))
    parser.add_argument("--mixed",action="store_true")
    parser.add_argument("--arithmetic",action="store_true")
    parser.add_argument("--brain",action="store_true")
    parser.add_argument("--continuation",action="store_true")
    parser.add_argument("--exploration",action="store_true")
    args=parser.parse_args()
    base=args.url.rstrip("/")
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
                                  headless=True,args=["--use-angle=swiftshader","--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900},device_scale_factor=1)
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
        page.goto(base,wait_until="domcontentloaded")
        page.wait_for_function("() => document.getElementById('neurons').textContent === '10.000'")
        assert page.locator("#scene canvas").count()==1
        assert page.locator("#scene-error").is_hidden()
        def command(action):
            result=page.request.post(base+"/api/control",data=action)
            assert result.ok,result.text()
            return result.json()
        command({"action":"pause"})
        command({"action":"reset","task":"identity"})
        page.wait_for_timeout(350)
        if args.mixed or args.arithmetic:
            with page.expect_response(lambda r:r.url.endswith('/api/control')):
                page.select_option("#task","arithmetic" if args.arithmetic else "mixed")
            page.locator("#task-scores").wait_for(state="visible")
        if args.continuation:
            page.locator('#continuation-controls').wait_for(state='visible')
            with page.expect_response(lambda r:r.url.endswith('/api/control')):
                page.select_option('#program-budget','16')
        if args.exploration:
            if not page.locator('#exploration').is_checked():
                with page.expect_response(lambda r:r.url.endswith('/api/control')):
                    page.locator('#exploration-control').click()
            assert page.locator('#exploration').is_checked()
        with page.expect_response(lambda r:r.url.endswith('/api/control')):
            page.select_option("#speed","0.2")
        with page.expect_response(lambda r:r.url.endswith('/api/control')):
            page.click("#start")
        # Keep the brain in view while waiting. Software WebGL rendering of the
        # fly body should not compete with the Python worker during this check.
        page.evaluate('() => window.scrollTo(0,0)')
        minimum=8 if args.arithmetic else 6 if args.mixed else 5
        print(f'Browser: waiting for {minimum} real episodes',flush=True)
        page.wait_for_function("n => Number(document.getElementById('episodes').textContent) >= n",arg=minimum,timeout=150000)
        with page.expect_response(lambda r:r.url.endswith('/api/control')):
            page.click("#start")
        state=page.request.get(base+"/api/state").json()
        # Finish a real sampled episode for the final screenshot; never inject a solution.
        for _ in range(state.get('program_limit',8)):
            if state["result"]:break
            with page.expect_response(lambda r:r.url.endswith('/api/control')):
                page.click("#step")
            state=page.request.get(base+"/api/state").json()
        assert state["episode"]>=minimum and state["updates"]>=minimum and not state["running"]
        if args.mixed or args.arithmetic:
            kinds=['identity','increment','decrement','double'] if args.arithmetic else ['identity','constant_one','constant_zero']
            assert state["task"]==('arithmetic' if args.arithmetic else 'mixed')
            assert min(state['per_task'][kind]['attempts'] for kind in kinds)>=2
            assert page.locator("#lesson-examples .example-pair").count()==3
        assert "def solve(x):" in state["source"] and state["result"]
        policy_checks={}
        if args.exploration:
            assert state['exploration'] and state['repetition']['empty_outputs']==0
            assert abs(sum(state['policy']['probabilities'])-1)<1e-9
            assert state['policy']['selected']==state['token']
            assert page.locator('#policy-probabilities meter').count()==8
            assert page.locator('#exploration').is_checked()
            meters=page.locator('#policy-probabilities meter').evaluate_all('(nodes) => nodes.map(n => n.value)')
            assert all(abs(a-b)<1e-9 for a,b in zip(meters,state['policy']['probabilities']))
            page.locator('#policy-panel').screenshot(path=str(output/'policy.png'))
            policy_checks=dict(exploration=True,probabilities_match=True,repetition=state['repetition'])
        continuation_checks={}
        if args.continuation:
            import numpy as np
            with np.load(Path(state['session'])/'live_state.npz',allow_pickle=False) as stored:
                weights=stored['readout_weights'].copy()
                baseline=json.loads(str(stored['metadata']))['readout']['baseline']
            with page.expect_response(lambda r:r.url.endswith('/api/control')):
                page.click('#reset')
            continued=page.request.get(base+'/api/state').json()
            assert continued['episode']==state['episode'] and continued['updates']==state['updates']
            assert continued['limit']==state['episode']+100 and continued['max_tokens']==16
            with np.load(Path(continued['session'])/'live_state.npz',allow_pickle=False) as stored:
                np.testing.assert_array_equal(weights,stored['readout_weights'])
                assert baseline==json.loads(str(stored['metadata']))['readout']['baseline']
            continuation_checks=dict(budget=16,weights_preserved=True,baseline_preserved=True,
                                     episode=continued['episode'],updates=continued['updates'],new_limit=continued['limit'])
            state=continued
        neural_checks={}
        if args.brain:
            page.locator('#brain-scene canvas').wait_for(state='visible')
            assert page.locator('#brain-error').is_hidden()
            data=state['neural']; geo=page.request.get(base+'/api/brain').json()
            assert len(data['counts'])==len(data['voltage_mv'])==len(geo['ids'])==10000
            assert data['window_spikes']==sum(data['counts'])==sum(data['trace'])
            assert geo['positioned']==8806 and geo['missing_positions']==1194
            page.wait_for_function("seq => Number(document.getElementById('brain-scene').dataset.sequence)===seq",arg=data['sequence'])
            assert int(page.locator('#brain-scene').get_attribute('data-active'))==data['active_neurons']
            before=page.locator('#brain-scene canvas').screenshot()
            page.wait_for_timeout(700)
            assert before==page.locator('#brain-scene canvas').screenshot(), 'paused neural image must stay unchanged'
            missing=next(i for i,p in enumerate(geo['positions']) if p is None)
            page.fill('#brain-id',str(geo['ids'][missing]));page.locator('#brain-search button').click()
            assert 'Soma konumu yok' in page.locator('#brain-selection').inner_text()
            active=next(i for i,c in enumerate(data['counts']) if c>0 and geo['positions'][i])
            page.fill('#brain-id',str(geo['ids'][active]));page.locator('#brain-search button').click()
            assert f"{data['voltage_mv'][active]:g} mV" in page.locator('#brain-selection').inner_text()
            page.select_option('#brain-mode','voltage')
            assert page.locator('#brain-frame').is_disabled()
            page.select_option('#brain-mode','anatomy');page.select_option('#brain-filter','output')
            page.select_option('#brain-filter','all');page.select_option('#brain-mode','spikes')
            page.locator('#brain-frame').fill('6');page.locator('#brain-frame').dispatch_event('input')
            assert '5–6 ms' in page.locator('#brain-frame-label').inner_text()
            page.locator('#brain-frame').fill('0');page.locator('#brain-frame').dispatch_event('input')
            page.check('#brain-edges');page.uncheck('#brain-edges')
            page.click('#brain-focus');page.locator('.brain-panel').screenshot(path=str(output/'full-cns.png'))
            page.click('#brain-focus');page.locator('.brain-panel').screenshot(path=str(output/'brain-live.png'))
            neural_checks=dict(neurons=10000,positioned=geo['positioned'],missing=geo['missing_positions'],
                               sequence=data['sequence'],window_spikes=data['window_spikes'],
                               active_neurons=data['active_neurons'],paused_pixels_unchanged=True,
                               checked=['API counts and trace','bodyId search with missing coordinates','measured voltage',
                                        'frame scrubber','filters and modes','CNS camera','edge overlay'])
        page.wait_for_timeout(400)
        page.screenshot(path=str(output/"desktop.png"),full_page=True)
        page.locator("#scene").screenshot(path=str(output/"fly-3d.png"))
        page.set_viewport_size({"width":390,"height":844});page.wait_for_timeout(500)
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(output/"mobile.png"),full_page=True)
        records=[json.loads(line) for line in (Path(state["session"])/"episodes.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(r["result"]["reward"]>0 if r["result"]["success"] else r["result"]["reward"]<0 for r in records)
        result=dict(status="passed" if not errors else "failed",errors=errors,
                    url=base,task_mode=state["task"],per_task=state.get("per_task"),neural=neural_checks,
                    continuation=continuation_checks,
                    policy=policy_checks,
                    engine="Chrome headless / software WebGL",session=state["session"],
                    episodes=state["episode"],updates=state["updates"],successes=state["successes"],
                    rewards=[r["result"]["reward"] for r in records],
                    screenshots=["desktop.png","fly-3d.png","mobile.png"],
                    checks=["actual WebGL canvas", "start/pause/step", "real generated Python", "signed rewards",
                            "readout updates", "mobile no horizontal overflow", "server left paused"])
        (output/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps(result,indent=2))
        browser.close()
        if errors:raise RuntimeError("browser errors occurred")


if __name__=="__main__":
    main()
