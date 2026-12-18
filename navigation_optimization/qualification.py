"""Conservative offline candidate gate; no hardware attestation is supplied."""
from navigation_optimization.paired_evaluation import stats


def qualify(full,near_path,native_contract_verified):
    reasons=[]
    if not native_contract_verified:reasons.append('native pose/sensor contract evidence missing')
    summaries={}
    identities={}
    for label,report,minimum in [('full',full,128),('near-path',near_path,64)]:
        rows=report.get('cases',[])
        if len(rows)<minimum:reasons.append(label+': insufficient independent cases')
        case_ids=[]
        for row in rows:
            case_id=row.get('case_id') if isinstance(row,dict) else None
            if not isinstance(case_id,str) or not case_id.strip():
                reasons.append(label+': invalid or missing case identity')
                continue
            case_ids.append(case_id)
        if len(set(case_ids))!=len(case_ids):reasons.append(label+': duplicate case identity')
        identities[label]=set(case_ids)
        if not rows:continue
        summary=stats(rows);summaries[label]=summary
        if summary['arrival_rate']<.95:reasons.append(label+': qualified arrival rate below 95%')
        if summary.get('unstable',0)/len(rows)>.01:reasons.append(label+': attitude failures above 1%')
        if summary['collision_rate']>.02:reasons.append(label+': near-obstacle termination above 2%')
    if identities['full'] & identities['near-path']:
        reasons.append('full and near-path reports overlap in case identity')
    return {'simulation_candidate_accepted':not reasons,'hardware_motion_allowed':False,
            'reasons':reasons,'summaries':summaries,
            'scope':'offline candidate gate, not real robot acceptance'}
