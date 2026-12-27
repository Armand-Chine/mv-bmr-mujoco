"""Offline checks on stored ground truth. Never imported by the receiver."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from . import RESULTS


def summarize(series,scale=1):
    v=np.asarray([s for s in series if s is not None],dtype=float)*scale
    if len(v)==0: return None
    stats=[np.min(v),np.mean(v),*np.percentile(v,[50,95,99]),np.max(v)]
    return {k:round(float(s),5) for k,s in zip(('min','mean','median','p95','p99','max'),stats)}


def cell(x,y):
    # Equal thirds of the singles half court. Count measured contacts only.
    if not (0<x<=6.70 and abs(y)<=2.59): return 'outside'
    return ('F','M','B')[int(np.digitize(x,[6.7/3,13.4/3]))]+str(1+np.digitize(y,[-5.18/6,5.18/6]))


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return json.loads(str(f['meta'])),{k:f[k] for k in f.files if k!='meta'}


def ground_margin(q):
    """Offline tilt and tyre-to-ground gaps from saved chassis geometry.

    For a cylinder the vertical support radius is r sin(theta)+h |cos(theta)|.
    Use its actual steering angle. The receiver only has encoder/IMU signals.
    """
    w,x,y,z=q[:,3:7].T
    vx=2*(x*z-w*y)
    vy=2*(y*z+w*x)
    vz=1-2*(x*x+y*y)
    tilt=np.degrees(np.arccos(np.clip(vz,-1,1)))
    hubs=(q[:,2]-.16*vz)[:,None]+vx[:,None]*[.34,.34,-.34,-.34]+vy[:,None]*[.31,-.31,.31,-.31]
    angle=q[:,12:20:2]
    proj=vy[:,None]*np.cos(angle)-vx[:,None]*np.sin(angle)
    clearance=hubs-.045*np.abs(proj)-.11*np.sqrt(np.maximum(0,1-proj*proj))
    return tilt,clearance


def analyze(meta,a):
    cfg=meta['config']
    t=a['ms']
    base=a['a'][:,:2]
    speed=np.linalg.norm(a['speed'],axis=1)
    home=np.asarray(cfg['home'])
    radius=np.linalg.norm(base-home,axis=1)
    offset=np.linalg.norm(a['goal']-home,axis=1)
    events=meta['events']
    serves=events[::2]
    hits=events[1::2]
    log=meta['log']
    captures=meta.get('captures',[])
    skipped=meta.get('skipped_shutters_ms',[])
    valid={row[0]:row[1] for row in captures if row[2] is not None}
    exposure=np.array(sorted(valid),dtype=int)
    problems=[]
    if any(row[1]<row[0]+cfg['latency']+cfg.get('inference_ms',0) for row in captures):
        problems.append('Exposure delivered before sensor latency')
    if cfg.get('timing')=='measured':
        if any(row[1]<row[0]+row[4]+cfg.get('inference_ms',0) for row in captures):
            problems.append('Exposure delivered before measured completion')
        if any(a[0]+a[4]>b[0] for a,b in zip(captures,captures[1:])):
            problems.append('Overlapping serial camera jobs')
        actual=sorted([r[0] for r in captures]+skipped)
        if actual!=[round(i*1000/cfg.get('camera_hz',160)) for i in range(len(actual))]:
            problems.append('Missing or repeated shutters')
    if any(e['side']!=('player','robot')[i%2] for i,e in enumerate(events)):
        problems.append('Invalid alternating stroke sequence')
    if any((not np.isfinite(v).all()) for v in a.values() if v.dtype.kind=='f'):
        problems.append('Nonfinite plant state')
    if any(r['ms']%cfg.get('control_ms',1) for r in log):
        problems.append('Decision outside controller ticks')
    def key(e):
        return round(1000*e['time'])
    def between(lo,hi,kind):
        return next((x for x in log if lo<=x['ms']<hi and x['event']==kind),None)
    def delay(e,start):
        return e['ms']-start if e is not None else None
    rows=[]
    hold=0
    choices={choice['shot']:choice for choice in meta.get('online_choices',[])}
    mode=meta.get('program')
    feeds=meta.get('feeds',[])
    intended=[]
    if mode in ('open','allcourt'):
        # A replay contains partner diagnostics, so also check that every
        # unchosen feed remains null after an interrupted or missed rally.
        if (len(choices)!=len(meta.get('online_choices',[])) or
            list(choices)!=list(range(1,len(choices)+1)) or
            len(choices)>len(feeds) or len(choices)<len(serves) or
            any((j in choices)!=(f is not None) for j,f in enumerate(feeds,1))):
            problems.append('Online partner decisions do not match selected shots')
        for j,f in enumerate(feeds,1):
            if f is None: break
            x,y=(f['x'],f['y']) if isinstance(f,dict) else (f.x,f.y)
            intended.append(cell(x,y))
            if j not in choices:continue
            decision=choices[j]
            if (decision.get('observations')!=16 or j>len(hits)+1 or
                decision['ms']-(key(hits[j-2]) if j>1 else 0)<150):
                problems.append(f'Shot {j} selected before incoming observations')
        if mode=='allcourt':
            for start in range(0,len(intended),9):
                played=intended[start:start+9]
                if len(set(played))!=len(played) or 'outside' in played:
                    problems.append(f'Invalid sector selection from shot {start+1}')
    swings={v['ms']:v for v in meta.get('bat_motion',[])}
    for i,serve in enumerate(serves):
        info=f'Shot {i+1}'
        start=key(serve)
        stop=key(serves[i+1]) if i+1<len(serves) else int(t[-1]+1)
        hit=hits[i] if i<len(hits) else None
        end=key(hit) if hit else stop
        detect=between(start,end,'detect')
        zone=between(start,end,'zone')
        track=between(start,end,'track')
        extension=next((k for k in meta.get('stretches',[]) if start<=k['ms']<end),None)
        if extension and (not cfg.get('stretch') or not track or extension['ms']<track['ms']):
            problems.append(f'{info} shoulder extension before the observed trajectory fit')
        row=dict(shot=i+1,player_ms=start,detect_delay_ms=delay(detect,start),
                 track_delay_ms=delay(track,start),fixes=track['fixes'] if track else None,
                 robot_ms=end if hit else None,flight_ms=end-start if hit else None,
                 return_contact=int(hit is not None))
        if cfg.get('stretch'): row['extension_ms']=extension['ms'] if extension else None
        if choices:
            choice=choices.get(i+1)
            previous=key(hits[i-1]) if i else 0
            if (choice is None or choice['ms']-previous<150 or choice['ms']>=start
                    or choice['observations']!=16 or choice['ms']!=meta['player'][i]['ms']):
                problems.append(f'{info} missing or premature online opponent decision')
            else:
                row.update(choice_ms=choice['ms'],choice_delay_ms=choice['ms']-previous)
                if i<len(intended): row['intended_zone']=intended[i]
        if cfg.get('swing')=='pivot':
            motion=swings.get(start)
            if motion is None:
                problems.append(f'{info} missing bat measurement')
            else:
                head=np.asarray(motion['head_mps'])
                if np.linalg.norm(head-motion['rotational_mps']-motion['handle_mps'])>1.e-7:
                    problems.append(f'{info} bat lever velocity inconsistent')
                row.update(angular_rad_s=np.linalg.norm(motion['angular_rad_s']),
                           rotation_mps=np.linalg.norm(motion['rotational_mps']),
                           head_mps=np.linalg.norm(head))
                if zone:
                    row['imu_speed_error_mps']=np.linalg.norm(head-zone['imu'][:3])
        if detect:
            trigger=detect.get('observation_ms',detect['ms'])
            if trigger<=start:
                problems.append(f'{info} used pre-impact exposure as trigger')
            if captures and (trigger not in valid or valid[trigger]>detect['ms']):
                problems.append(f'{info} trigger packet was unavailable')
            needed=10 if cfg['mode']=='ekf' else 20
            if track and (track['ms']<detect['ms'] or track['fixes']<needed):
                problems.append(f'{info} full predictor used insufficient points')
            if track and 'first_exposure_ms' in track:
                first=track['first_exposure_ms']
                last=track['last_exposure_ms']
                left,right=np.searchsorted(exposure,[first,last+1])
                samples=exposure[left:right]
                if (first<trigger or first<=start or last>track['ms'] or
                        len(samples)<track['fixes'] or any(valid[k]>track['ms'] for k in samples)):
                    problems.append(f'{info} late fit included invalid or unavailable exposures')
                row['first_fix_ms']=first
                row['last_fix_at_track_ms']=last
                row['fix_window_ms']=last-first
            if zone and zone.get('imu_last_ms',-10000)+cfg.get('imu_ms',3)>zone['ms']:
                problems.append(f'{info} unavailable IMU packet')
            row['trigger_exposure_ms']=detect.get('observation_ms')
            row['estimated_time_error_ms']=detect['estimated_ms']-start
        elif hit:
            problems.append(f'{info} has contact without a detected opponent stroke')
        if not track and hit: problems.append(f'{info} has impact without tracked flight')
        prior=(t>=hold)&(t<(detect['ms'] if detect else end))
        if cfg['return_home'] and np.any(offset[prior]>.000001):
            problems.append(f'{info} left the centre target before detecting a stroke')
        if zone:
            if not detect or zone['ms']!=detect['ms'] or not cfg['early']:
                problems.append(f'{info} invalid early prediction')
            row.update(sep_x=zone['xy'][0],sep_y=zone['xy'][1],sep_area=zone['area'])
        elif cfg['early'] and detect and not between(start,end,'imu_unavailable'):
            problems.append(f'{info} missing early prediction')
        if track and any(start<=entry[0]<track['ms'] for entry in meta['aims']):
            problems.append(f'{info} predicted intercept before trajectory fit')
        if hit is not None:
            x,y,z=hit['position']
            kick=between(end,stop,'racket_pulse')
            ready=between(end,stop,'ready')
            reset=kick or between(end,stop,'miss_timeout')
            period=(t>=start)&(t<stop)
            returning=(t>end)&(t<stop)
            if reset is not None: returning&=t>=reset['ms']
            else: returning[:]=False
            if not cfg['return_home']: returning[:]=False
            base_at_end=base[np.searchsorted(t,end,side='right')-1]
            row['horizontal_reach_m']=float(np.linalg.norm(base_at_end-[x,y]))
            last=np.searchsorted(t,stop)-1
            settled=np.where(returning&(radius<=.09)&(speed<=.28))[0]
            first=next((j for j in settled if j+6<=last and
                        np.all(radius[j:j+7]<.09) and np.all(speed[j:j+7]<.28)),None)
            row.update(x=x,y=y,z=z,zone=cell(x,y),at_contact_m=float(np.linalg.norm(base_at_end-home)),
                       contact_offset=hit['offset'],impulse_Ns=hit['impulse'],
                       peak_mps=speed[period].max(),exit_mps=np.linalg.norm(hit.get('com_outgoing',hit['outgoing'])),
                       net_m=meta['net'][2*i+1]['clearance'] if len(meta['net'])>2*i+1 else None,
                       pulse_ms=delay(kick,end),recenter_ms=delay(reset,end),
                       ready_ms=delay(ready,end),settled_ms=int(t[first]-end) if first is not None else None,
                       next_player_or_end_m=radius[last],at_next_mps=speed[last],window_ms=stop-end)
            if reset:
                hold=reset['ms']
                if kick and not 1<=hold-end<=cfg.get('control_ms',4):
                    problems.append(f'{info} recoil not followed by recovery on the next cycle')
                if cfg['return_home'] and np.linalg.norm(np.asarray(reset['goal'])-home)>1e-6:
                    problems.append(f'{info} invalid recovery command')
                if cfg['return_home'] and np.any(offset[(t>=hold)&(t<stop)]>.000001):
                    problems.append(f'{info} changed recovery goal before next stroke')
                if cfg.get('impact_monitor'):
                    sample=reset.get('impulse_sample_ms')
                    estimate=reset.get('estimated_Ns')
                    if not kick or sample!=end+1 or sample>hold or estimate is None or estimate<.018:
                        problems.append(f'{info} invalid momentum observation or trigger')
                    else:
                        row.update(impulse_sample_ms=sample,estimated_Ns=estimate,
                                   impulse_error_Ns=abs(estimate-hit['impulse']))
            else:
                problems.append(f'{info} no recovery after contact')
                hold=end+5
            if hit['offset']>1.000001 or hit['impulse']<=0 or abs(hit['restitution_residual'])>1e-7:
                problems.append(f'{info} physical contact invariant')
            aims=[r for r in meta['aims'] if start<r[0]<end]
            if aims:
                aim=aims[-1]
                row.update(aim_xy_m=np.linalg.norm(np.asarray(aim[1:3])-[x,y]),
                           aim_dt_ms=aim[4]-end,final_fit_lead_ms=end-aim[0],planned_z_m=aim[3])
                if cfg['mode']=='paper' and any(r[-1]!=1. for r in aims):
                    problems.append(f'{info} mixed in a physical prediction')
        elif 'miss' in meta:
            miss=meta['miss']
            time_ms=int(miss['ms'])
            timeout=between(start,stop,'miss_timeout')
            last=next((q for q in reversed(meta['aims']) if start<=q[0]<stop),None)
            row.update(closest_ms=time_ms,closest_center_m=np.linalg.norm(miss['delta']),
                       miss_timeout_ms=timeout['ms'] if timeout else None,
                       last_expected_ms=round(last[4]) if last else None,
                       landing_ms=meta.get('end_ms'),miss_outcome=meta['status'])
        rows.append({k:round(float(q),6) if isinstance(q,(float,np.floating)) else q for k,q in row.items()})
    if len([l for l in log if l['event']=='detect'])!=sum(r['detect_delay_ms'] is not None for r in rows):
        problems.append('Extra or premature visual trigger')
    if len(meta.get('stretches',[]))!=sum(r.get('extension_ms') is not None for r in rows):
        problems.append('Unexpected outward shoulder command')
    rim_reaction=handle_reaction=None
    if cfg.get('impact_monitor'):
        expected=[key(h)+1 for h in hits]
        measured=[l.get('impulse_sample_ms') for l in log if l['event']=='racket_pulse']
        # A rigid rim collision can elicit a real recoil as well. It ends
        # the rally and never counts as a clean bed strike. Only identify
        # this offline when the exact obstacle and 1 kHz tick agree.
        if (meta['status']=='frame' and meta.get('obstacle','').startswith('racket_rim_')
                and measured and measured[-1]==meta.get('end_ms',-2)+1):
            rim_reaction=measured.pop()
        if (meta['status']=='body' and meta.get('obstacle')=='racket_handle'
                and measured and measured[-1]==meta.get('end_ms',-2)+1):
            handle_reaction=measured.pop()
        if expected!=measured: problems.append('Missing, duplicate or spurious momentum observation')
    if meta['status']=='landed' and (len(hits)!=len(meta['feeds']) or len(meta['net'])!=len(events)
                                     or any(n['clearance']<=0 for n in meta['net'])):
        problems.append('Inconsistent finished rally')
    def metric(name): return summarize(r.get(name) for r in rows)
    def count(name): return sum(r.get(name) is not None for r in rows)
    mpc=meta.get('mpc_applied',[])
    solves=meta.get('mpc_solves',[])
    if any(b-a<cfg.get('solver_ms',0) for a,b in mpc): problems.append('Early MPC command')
    if solves:
        due={t:t+budget for t,elapsed,budget in solves}
        if any(t not in due or finish<due[t] for t,finish in mpc):
            problems.append('Controller used unavailable MPC solution')
        if cfg.get('timing')=='measured' and any(elapsed>budget for t,elapsed,budget in solves):
            problems.append('Unaccounted solver delay')
    if any(not (.599<=v[3]<=1.801) for v in meta['aims']):
        problems.append('Planned strike outside the specified vertical range')
    vision=np.array(meta['vision']).reshape(-1,7)
    positions=a['a']
    tilt,gaps=ground_margin(positions)
    if tilt.max()>20.:
        problems.append('Chassis tilted by more than 20 degrees')
    if np.any(np.min(gaps,axis=1)>.03):
        problems.append('All four tyres were more than 30 mm above the floor')
    for row in rows:
        end=row.get('robot_ms')
        hi=end+row['window_ms'] if end else t[-1]+1
        segment=(t>=row['player_ms'])&(t<hi)
        if not np.any(segment): continue
        row['max_tilt_deg']=round(float(tilt[segment].max()),5)
        row['max_wheel_gap_mm']=round(float(max(0.,gaps[segment].max())*1000),3)
        row['two_wheels_up_ms']=int(np.sum(np.sum(gaps[segment]>.005,axis=1)>=2)*5)
    # Estimate rolling/sliding at the recorded 200 Hz; never fed back.
    stride=np.diff(t)*.001
    rolling=.11*np.diff(positions[:,13:20:2],axis=0)/stride[:,None]
    yaw=2*np.arctan2(positions[:,6],positions[:,3])
    direction=positions[:,12:20:2]+yaw[:,None]
    wheel=np.array([(rolling*np.cos(direction[1:])).mean(axis=1),
                    (rolling*np.sin(direction[1:])).mean(axis=1)]).T
    angles=positions[:,7:12]
    if np.any(angles<np.array([-3.14,-3.08,-2.6,-2.8,-3.14])-.01) or np.any(
            angles>np.array([3.14,1.55,2.6,2.8,3.14])+.01):
        problems.append('Joint travel exceeded a mechanical limit by more than 0.01 rad')
    if np.any(np.abs(positions[:,1])>2.70) or np.any((positions[:,0]<.47)|(positions[:,0]>6.32)):
        problems.append('Chassis centre exceeded the half-court boundary margin')
    if cfg.get('boundary_guard') and meta.get('arm_contacts'):
        problems.append('Arm self-contact exceeded the clearance threshold')
    summary=dict(status=meta['status'],vision=cfg['vision'],detector=cfg.get('detector') if cfg['vision']=='rgb' else None,
                 predictor=cfg['mode'],seed=cfg['seed'],partner=cfg.get('partner','single'),
                 partner_updates=meta.get('partner_updates',0),duration_s=meta.get('end_ms',int(t[-1]))/1000,
                 wall_s=round(meta['elapsed_s'],2),requested=len(meta['feeds']),opponent_strokes=len(serves),
                 robot_hits=len(hits),contacts=len(events),crossings=len(meta['net']),
                 min_clearance_m=round(min((p['clearance'] for p in meta['net']),default=0.),5),
                 landing=meta.get('end_position'),zones=sorted({r['zone'] for r in rows if 'zone' in r and r['zone']!='outside'}),
                 path_m=round(float(np.linalg.norm(np.diff(base,axis=0),axis=1).sum()),3),
                 span_m=np.ptp(base,axis=0).round(3).tolist(),max_speed_mps=round(float(speed.max()),3),
                 max_distance_from_center_m=round(float(radius.max()),3),
                 detection_ms=metric('detect_delay_ms'),full_fit_ms=metric('track_delay_ms'),
                 fix_window_ms=metric('fix_window_ms'),first_fix_logged=count('first_fix_ms'),
                 actual_z_m=metric('z'),planned_z_m=metric('planned_z_m'),
                 joint_min_rad=angles.min(0).round(5).tolist(),joint_max_rad=angles.max(0).round(5).tolist(),
                 flight_ms=metric('flight_ms'),pulses=count('pulse_ms'),pulse_delay_ms=metric('pulse_ms'),
                 commanded_returns=count('recenter_ms') if cfg['return_home'] else 0,
                 ready=count('ready_ms'),settled=count('settled_ms'),recovery_ms=metric('settled_ms'),
                 distance_before_next_stroke_or_end_m=metric('next_player_or_end_m'),
                 final_aim_xy_m=metric('aim_xy_m'),final_aim_dt_ms=metric('aim_dt_ms'),
                 camera_pairs=meta['camera_pairs'],missing=meta['missing'],base_fixes=meta['base_fixes'],
                 timing=cfg.get('timing','fixed'),baseline_m=cfg.get('baseline',2.6),skipped_shutters=len(skipped),
                 shutter_slots=meta['camera_pairs']+len(skipped),
                 exposure_ms=cfg.get('exposure_ms',0),optical_offsets_px=meta.get('optical_offsets_px'),
                 full_searches=sum(bool(c[5]) for c in captures),regional_searches=meta.get('regional_searches',0),
                 camera_delivery_ms=summarize(c[1]-c[0] for c in captures),
                 camera_wall_ms=summarize(c[4] for c in captures),
                 stereo_error_mm=summarize(np.linalg.norm(vision[:,1:4]-vision[:,4:7],axis=1),1000),
                 odometry_error_mm=summarize(np.linalg.norm(base-a['local'],axis=1),1000),
                 wheel_slip_mps=summarize(np.linalg.norm(wheel-a['speed'][1:],axis=1)),
                 arm_max_Nm=np.asarray(meta['arm_max']).round(3).tolist(),saturated_ms=meta['saturation_ticks'],
                 mpc_calls=meta['mpc_calls'],mpc_wall_ms=summarize(meta['mpc_step_ms']),
                 solver_wall_ms=summarize(s[1] for s in solves),
                 mpc_simulated_ms=summarize(b-a for a,b in mpc),problems=problems)
    summary.update(tilt_deg=summarize(tilt),max_tilt_ms=int(t[np.argmax(tilt)]),
                   max_wheel_gap_mm=round(float(max(0.,gaps.max())*1000),3),
                   two_wheels_up_ms=int(np.sum(np.sum(gaps>.005,axis=1)>=2)*5),
                   balance_enabled=cfg.get('stability',False),balance_ms=meta.get('balance_ms',0))
    summary.update(camera_hz=cfg.get('camera_hz',160),controller=cfg.get('controller','nmpc'),
                   stretch=cfg.get('stretch',False),extensions=count('extension_ms'),
                   horizontal_reach_m=metric('horizontal_reach_m'),
                   pixel_grid=cfg.get('pixel_grid',0),boundary_guard=cfg.get('boundary_guard',False),
                   boundary_ticks=meta.get('boundary_ticks'),tuned_home=cfg.get('tuned_home',False),
                   arm_contacts=meta.get('arm_contacts'),impact_monitor=cfg.get('impact_monitor',False),
                   impulse_error_Ns=metric('impulse_error_Ns'),rim_reaction_ms=rim_reaction,
                   handle_reaction_ms=handle_reaction)
    if choices:
        summary.update(online_choices=len(choices),choice_delay_after_return_ms=summarize(
            r.get('choice_delay_ms') for r in rows[1:]))
    if mode=='allcourt':
        summary.update(intended_sectors=intended,unique_sector_blocks=len(intended)//9)
    if cfg.get('swing')=='pivot':
        summary.update(swing='pivot',angular_rad_s=metric('angular_rad_s'),rotation_mps=metric('rotation_mps'),
                       head_mps=metric('head_mps'),imu_speed_error_mps=metric('imu_speed_error_mps'),
                       imu_limits=meta['imu_limits'],imu_unavailable=sum(r['event']=='imu_unavailable' for r in log))
    return summary,rows


def audit(path,strict=False,require_settled=False):
    summary,rows=analyze(*read(path))
    base=path.with_suffix('')
    Path(str(base)+'_audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    with Path(str(base)+'_shots.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    print(path.name,*(f'{k}={summary[k]}' for k in
         ('status','contacts','robot_hits','pulses','ready','settled','path_m','span_m','zones','problems')))
    if strict and (summary['problems'] or summary['status']!='landed' or
                   summary['pulses']!=summary['robot_hits'] or len(summary['zones'])!=9
                   or summary['first_fix_logged']!=summary['robot_hits']):
        raise SystemExit('Audit failed')
    if require_settled and (not summary['robot_hits'] or summary['commanded_returns']!=summary['robot_hits']
                            or summary['settled']!=summary['robot_hits']):
        raise SystemExit('Some recoveries were not complete before the next stroke or end of recording')
    return summary


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--name',default='practice')
    cli.add_argument('--strict',action='store_true',help='also require a complete nine-zone rally with wrist pulses')
    cli.add_argument('--require-settled',action='store_true')
    a=cli.parse_args()
    if not a.name.replace('_','').replace('-','').isalnum(): cli.error('Use a simple recording name')
    audit(RESULTS/(a.name+'.npz'),a.strict,a.require_settled)
