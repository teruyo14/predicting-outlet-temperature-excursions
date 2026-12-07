"""Build the four-grid table and verify the post hoc selection and reference-free alerts."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"data/additional-verification"

def four_grids():
    raw=pd.concat([pd.read_csv(BASE/"grid.csv"),pd.read_csv(BASE/"grid64.csv")],ignore_index=True)
    rows=[]
    for h,g in raw.groupby("grid"):
        def row(purpose,term):
            pick=g[(g.purpose==purpose)&g.case.str.contains(term,regex=False)]
            assert len(pick)==1
            return pick.iloc[0]
        a,b=[row("amplification",suffix) for suffix in ("RC000","RC025")]
        u,v=[row("interaction","pulse_R+4_C040_"+s).peak for s in ("RC000","RC025")]
        x,y=[row("interaction","steady_R+4_C040_"+s).peak for s in ("RC000","RC025")]
        rows.append(dict(cells_per_height=int(h),threshold_negative_rotation=row("below","R-4").peak,
                         threshold_positive_rotation=row("above","R+4").peak,positive_perfect=a.positive,
                         negative_perfect=a.negative,positive_resistive=b.positive,negative_resistive=b.negative,
                         amplification_percent=100*(b.peak/a.peak-1),interaction=(v-u-y+x)/x))
    return pd.DataFrame(rows).sort_values("cells_per_height")

def verify():
    z=pd.read_csv(ROOT/"data/pressure-harmonics/analysis/derived/peak_age.csv")
    c=z[(z.grid=="gpu32")&z.case.isin(z[z.grid=="gpu48"].case)].copy()
    c['distance']=abs(c.direct_value.abs()-.23)
    for high,sign,phase in [(False,-4,7),(True,4,5)]:
        subset=c[(c.direct_value.abs()>.23)==high];nearest=subset.loc[subset.distance.idxmin()]
        assert nearest['case']==f'A2_P2_Re9_E45_H35_R{sign:+d}' and nearest.phase==phase and nearest.lag==.625
    q=pd.read_csv(ROOT/"data/pulsating-contact/analysis/derived/interactions.csv")
    q=q[(q.grid=="gpu48")&(q.observable=="fixed_0.75")&(q.resistance==.25)]
    nearest=q.loc[(q.interaction.abs()-.01).abs().idxmin()]
    assert nearest['case']=='A2_P2_pulse_R+4_C040_RC025' and nearest.phase==6
    table=four_grids();np.testing.assert_allclose(nearest.interaction,table[table.cells_per_height==48].interaction.iloc[0],atol=1e-12)
    r=pd.read_csv(BASE/"rank.csv")
    assert len(r)==1152 and not r.duplicated(['case','phase','interval']).any()
    np.testing.assert_array_equal(r.flag,r.rank32_gap<=2*r.rank_disagreement)
    ref=z[z.grid=='gpu48'][['case','phase','lag','sign_flip']]
    merged=r.merge(ref,left_on=['case','phase','interval'],right_on=['case','phase','lag'],validate='one_to_one')
    assert len(merged)==len(r)
    np.testing.assert_array_equal(merged.direct_sign_change,merged.sign_flip)
    print(pd.crosstab(r.flag,r.direct_sign_change))
    print(table.to_string(index=False))

if __name__=="__main__":verify()
