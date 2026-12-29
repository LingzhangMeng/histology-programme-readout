#!/usr/bin/env python3
"""111b_continuation_gate_update.py — consolidate post-handoff candidate gates; no outcomes."""
from pathlib import Path
import json
import pandas as pd
from config import OUT_T

T=Path(OUT_T)
q=pd.read_csv(T/'111a_gse296821_cloupe_qc.csv')
assert set(q.registration_gate)=={'PASS_EDGE_PADDING','FAIL_COORDINATES_EXCEED_IMAGE'}
rows=[
 dict(accession='GSE333529',status='COMPLETE_PROSPECTIVE_COHORT',eligible_new_cohort=True,next_requirement='None; preserve frozen result.'),
 dict(accession='GSE226533',status='COMPLETE_PROSPECTIVE_COHORT_DISCORDANT',eligible_new_cohort=True,next_requirement='Preserve frozen negative/boundary result; no retuning.'),
 dict(accession='GSE296821',status='BLOCKED_ONE_IMAGE_EVALUABLE_DONOR',eligible_new_cohort=False,next_requirement='DCD13 registration transform or corrected coordinates; count thinning disallowed for Loupe thirds.'),
 dict(accession='GSE300341',status='BLOCKED_TECHNICAL_REPLICATES_DONOR_MAP',eligible_new_cohort=False,next_requirement='Verified section-to-patient map.'),
 dict(accession='GSE302677',status='BLOCKED_GROUP_POOLED_MATRICES',eligible_new_cohort=False,next_requirement='Spot-to-patient map or unpooled sections.'),
 dict(accession='GSE171406',status='BLOCKED_NO_RELIABLE_PHYSICAL_SCALE',eligible_new_cohort=False,next_requirement='Trusted human-image scale; edited 72-dpi TIFF tag is insufficient.'),
 dict(accession='GSE245870',status='BLOCKED_NO_H&E_GEOMETRY',eligible_new_cohort=False,next_requirement='H&E, positions and scale factors.'),
]
out=pd.DataFrame(rows)
out.to_csv(T/'111b_continuation_gates.csv',index=False)
summary=dict(completed_prospective_cohorts=2,required_prospective_cohorts=5,remaining=3,
             prospective_concordant_cohorts=1,prospective_discordant_cohorts=1,
             active_candidate=None,active_candidate_donors=[],
             gse296821_image_evaluable_donors=int(q.image_evaluable.sum()),
             gse296821_count_thinning_allowed=False,
             full_five_cohort_confirmatory_ready=False)
(T/'111b_prospective_status.json').write_text(json.dumps(summary,indent=2)+'\n')
print(out.to_string(index=False));print(json.dumps(summary,indent=2))
