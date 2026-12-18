"""Пересборка стоянок, модели и результатов из исходной выгрузки."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
CUT = pd.Timestamp('2025-10-01')
FEATURES = ['client_rate','load','weekday','freeze','repair','station_rate','hour','norm_hours']
LIMITS = [30, 60, 108]


def reconstruct(read):
    station = read('stations')
    ops = read('operations').drop(columns='op_name')
    count = len(ops)
    ops = ops.drop_duplicates().copy()
    unique = len(ops)
    prefix = station.drop_duplicates('station_code').set_index('station_code')
    lookup = pd.Series(prefix.index, index=prefix.index.str[:5])
    lookup = lookup[~lookup.index.duplicated(keep=False)]
    invalid = ~ops.station_code.isin(prefix.index)
    ops.loc[invalid,'station_code'] = ops.loc[invalid,'station_code'].str[:5].map(lookup)
    ops = ops.sort_values(['wagon_number','op_ts','op_code'])
    ops['visit'] = ops.op_code.eq('ПРИБ').groupby(ops.wagon_number).cumsum()
    # Внутри интервала от прибытия до следующего прибытия восстанавливаем
    # повреждённый код только при единственной известной станции.
    visit_station = ops.groupby(['wagon_number','visit']).station_code
    single = visit_station.transform('nunique').eq(1) & ops.visit.gt(0)
    ops['station_code'] = ops.station_code.fillna(visit_station.transform('first').where(single))
    unresolved = int(ops.station_code.isna().sum())
    ops = ops.dropna(subset=['station_code'])
    ids = ['wagon_number','visit','station_code']
    grouped = ops.groupby(ids+['op_code']).op_ts
    repeats = grouped.size().unstack(fill_value=0).max(axis=1)
    events = grouped.first().unstack()
    events = events.loc[repeats.eq(1)].dropna(subset=['ПРИБ','ОТПР']).reset_index()
    report = read('stays_report')[['wagon_number','station_code','arrival_ts','client_id','cargo_code','op_type','norm_hours','stay_id']]
    keys = ['wagon_number','station_code','arrival_ts']
    events = events.rename(columns={'ПРИБ':'arrival_ts','ОТПР':'departure_ts'})
    s = events.merge(report.drop_duplicates(keys,keep=False),on=keys,validate='many_to_one')
    s['arr'] = pd.to_datetime(s.arrival_ts)
    s['dep'] = pd.to_datetime(s.departure_ts)
    s = s[s.dep.ge(s.arr)].copy()
    s['norm_hours'] = s.norm_hours.astype(float)
    deadline = s.arr + pd.to_timedelta(s.norm_hours,unit='h')
    s['excess'] = (s.dep-deadline).dt.total_seconds().clip(lower=0)/3600
    s['y'] = s.excess.gt(0).astype(int)
    # Каждый интервал учитывается один раз. Неоднозначные цепочки выделяются целиком.
    last = s.arr.copy()
    valid = pd.Series(True,index=s.index)
    pieces = {}
    stages = [('РЕМ_ОТСТ','До ремонта'),('РЕМ_ВЫП','Ремонт'),('ПОДАЧА','Ожидание подачи'),
              ('НАЧ_ГРОП','Ожидание начала работ'),('ОКОН_ГРОП','Грузовая операция'),
              ('ОФОРМ','Документы'),('УБОРКА','Ожидание уборки'),('departure_ts','Ожидание отправления')]
    valid &= s.РЕМ_ОТСТ.isna().eq(s.РЕМ_ВЫП.isna())
    valid &= s.ОФОРМ.notna().eq(s.op_type.eq('погрузка'))
    for code,label in stages:
        t = pd.to_datetime(s[code])
        if code in ['ПОДАЧА','НАЧ_ГРОП','ОКОН_ГРОП','УБОРКА']:
            valid &= t.notna()
        valid &= t.isna() | t.ge(last)
        start = last.where(last.ge(deadline),deadline)
        pieces[label] = (t-start).dt.total_seconds().clip(lower=0).fillna(0)/3600
        last = t.fillna(last)
    parts = pd.DataFrame(pieces).where(valid,0,axis=0)
    parts['Неясная последовательность'] = s.excess.where(~valid,0)
    assert np.allclose(parts.sum(axis=1),s.excess)
    (parts.sum()/24).rename('вагоно-сутки').to_csv(OUT/'stages.csv',encoding='utf-8-sig')
    s['late_stage'] = parts.idxmax(axis=1).where(s.y.eq(1),'В пределах нормы')
    audit = dict(operations=count,duplicates=count-unique,invalid_codes=int(invalid.sum()),
                 unresolved_rows=unresolved,closed_unique_chains=len(events),matched=len(s),
                 report_rows=len(report),ambiguous_stages=int((~valid).sum()),annual_days=s.excess.sum()/24)
    return s,station,audit


def features(s,station,read):
    s = s.merge(station[['station_code','station_name','capacity_wagons']],on='station_code')
    for key in ['client','station']:
        col = 'client_id' if key=='client' else 'station_code'
        hist = s.sort_values('dep')[['dep',col,'y']].copy()
        hist['n'] = hist.groupby(col).cumcount()+1
        hist['rate'] = hist.groupby(col).y.cumsum()/hist.n
        h = pd.merge_asof(s.sort_values('arr')[['stay_id','arr',col]],hist,
                          left_on='arr',right_on='dep',by=col,allow_exact_matches=False)
        s = s.merge(h[['stay_id','n','rate']].rename(columns={'n':key+'_n','rate':key+'_rate'}),on='stay_id')
    daily = read('station_daily')
    daily['date'] = pd.to_datetime(daily.date)
    s = pd.merge_asof(s.sort_values('arr'),daily.sort_values('date'),left_on='arr',right_on='date',by='station_code')
    s['load'] = pd.to_numeric(s.wagons_on_station)/pd.to_numeric(s.capacity_wagons)
    s = s.merge(read('cargo')[['cargo_code','freezes']],on='cargo_code',how='left')
    s = s.merge(read('wagons')[['wagon_number','next_repair_date']],on='wagon_number',how='left')
    s = s.merge(read('clients')[['client_id','client_name']],on='client_id',how='left')
    s['weekday'] = s.arr.dt.weekday
    s['hour'] = s.arr.dt.hour
    s['freeze'] = (s.freezes.eq('1') & s.arr.dt.month.isin([12,1,2])).astype(int)
    s['repair'] = (s.arr>pd.to_datetime(s.next_repair_date)).astype(int)
    return s


def fit(train, target):
    # Аддитивный градиентный бустинг. На каждом шаге выбираем один признак
    # и учим поправку логарифма шансов в его интервалах по остаткам.
    cuts = {}
    bins = {}
    weights = {}
    for c in FEATURES:
        v = train[c].fillna(-1).to_numpy()
        cuts[c] = np.unique(np.quantile(v,np.linspace(0,1,33)))
        bins[c] = np.searchsorted(cuts[c],v)
        weights[c] = np.zeros(len(cuts[c])+1)
    bias = np.log(target.mean()/(1-target.mean()))
    logit = np.full(len(train),bias)
    for _ in range(120):
        p = 1/(1+np.exp(-logit))
        best_gain = -1
        for c,b in bins.items():
            n = len(weights[c])
            grad = np.bincount(b,target-p,minlength=n)
            curvature = np.bincount(b,p*(1-p),minlength=n)+20
            gain = np.sum(grad**2/curvature)
            if gain>best_gain:
                best_gain,best,step = gain,c,0.12*grad/curvature
        weights[best] += step
        logit += step[bins[best]]
    return bias,cuts,weights


def score(model, data):
    bias,cuts,weights = model
    contributions = pd.DataFrame({c:weights[c][np.searchsorted(cuts[c],data[c].fillna(-1))] for c in FEATURES},index=data.index)
    return 1/(1+np.exp(-bias-contributions.sum(axis=1))),contributions


def run(folder):
    OUT.mkdir(exist_ok=True)
    def read(name):
        return pd.read_csv(folder/(name+'.csv'),dtype=str)
    s,stations,audit = reconstruct(read)
    s = features(s,stations,read)
    train = s[(s.arr<CUT)&(s.dep<CUT)]
    test = s[s.arr.ge(CUT)].copy()
    model = fit(train,train.y.to_numpy())
    test['model'],contrib = score(model,test)
    test['factors'] = ['|'.join(row[:3]) for row in np.array(FEATURES)[np.argsort(-contrib.to_numpy(),axis=1,kind='stable')]]
    test['rules'] = (2*test.load.gt(1).astype(int)+2*test.client_rate.gt(.6).astype(int)+
                     test.freeze+test.repair+test.weekday.isin([4,5]).astype(int)+test.load.fillna(0)/10)
    test['day'] = test.arr.dt.strftime('%Y-%m-%d')
    controls = []
    for seed in [42,43,44,45,46]:
        rng = np.random.default_rng(seed)
        shuffled,_ = score(fit(train,rng.permutation(train.y)),test)
        if seed==42:
            test['shuffle'] = shuffled
        ordered = test.assign(control=shuffled).sort_values(['control','stay_id'],ascending=[False,True])
        chosen = ordered.groupby('day').head(108)
        controls.append(dict(seed=seed,precision=chosen.y.mean(),share=chosen.excess.sum()/test.excess.sum()))
    pd.DataFrame(controls).to_csv(OUT/'shuffle_checks.csv',index=False)
    cold = test.copy()
    cold['client_rate'] = np.nan
    test['masked_client'],_ = score(model,cold)
    test['masked_rules'] = test.rules - 2*test.client_rate.gt(.6).astype(int)
    metrics = []
    for method in ['rules','model','shuffle','masked_client','masked_rules']:
        rank = test.sort_values([method,'stay_id'],ascending=[False,True]).groupby('day').cumcount()+1
        test['rank_'+method] = rank
        for k in LIMITS:
            rows = test.loc[test['rank_'+method]<=k]
            metrics.append(dict(method=method,k=k,n=len(rows),precision=rows.y.mean(),
                                share=rows.excess.sum()/test.excess.sum(),days=rows.excess.sum()/24))
    audit.update(train=len(train),test=len(test),positive=test.y.mean(),cold_clients=int(test.client_n.isna().sum()),
                 test_days=test.excess.sum()/24,days=test.day.nunique())
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    cols=['stay_id','wagon_number','day','arr','client_name','station_name','norm_hours','excess','late_stage',
          'client_n','factors','rank_rules','rank_model','model','rules']+FEATURES
    test[list(dict.fromkeys(cols))].to_csv(OUT/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(audit,flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    run(parser.parse_args().data)

