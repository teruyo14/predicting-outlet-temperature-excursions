from extra_score import *
def main():
    reports=[];hh=sha(SH/'prediction_lock.json');case=cases()[15];keycase=key(case)
    for r in json.loads((SH/'prediction_lock.json').read_text())['rows']:
        if r['i']!=15:continue
        sign,name=r['sign'],r['profile'];stem=keycase+f'_{sign:+d}_{name}'
        def read(src,grid):
            with np.load(SH/src/(stem+'_'+grid+'.npz')) as z:
                if grid!='rank64':assert str(z['lock'])==hh
                return extrema(z['t'],z['y'])
        G,M,H=read('direct','medium'),read('direct','fine'),read('audit','rank64')
        A=read('audit','medium') if name!='cosine' else None
        rr=dict(case=keycase,profile=name,sign=sign)
        for label,stats in [('direct',G),('fine',M),('rank32',r),('rank64',H),('noax',A)]:
            for k in ['tp','tm','pos','neg','ceiling','lag']:rr[label+'_'+k]=stats[k] if stats else ''
        reports.append(rr)
    save('shape_audit.csv',reports)
if __name__=='__main__':main()

