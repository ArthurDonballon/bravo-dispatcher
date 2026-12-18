"""Создать автономную страницу по сохранённой проверочной выборке."""
from pathlib import Path
import argparse
from datetime import date
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent


def explain(row):
    n = row.client_n
    rates = f'{row.client_rate:.0%} из {n:.0f} завершённых стоянок клиента превысили норматив' if pd.notna(n) else 'У клиента ещё нет завершённых стоянок'
    load = f'Последняя известная загрузка станции — {row.load:.0%} мощности' if pd.notna(row.load) else 'Нет сведений о загрузке'
    factors = {
        'client_rate':(rates,'Уточнить у клиента готовность фронта и смены'),
        'load':(load,'Уточнить у станции очередь на подачу'),
        'weekday':('Прибытие в '+['понедельник','вторник','среду','четверг','пятницу','субботу','воскресенье'][row.weekday],'Согласовать ближайшую рабочую смену'),
        'station_rate':(f'На этой станции {row.station_rate:.0%} прошлых закрытых стоянок вышли за норматив','Сверить план подачи со станцией'),
        'hour':(f'Час прибытия по Москве — {row.hour:02d}:00','Уточнить передачу вагона следующей смене'),
        'freeze':(('Смерзающийся груз зимой','Проверить наличие разогрева') if row.freeze else ('Зимний фактор смерзания отсутствует','Проверить готовность фронта')),
        'repair':(('Плановая дата ремонта прошла','Уточнить технический статус у депо') if row.repair else ('Плановая дата ремонта впереди','Проверить готовность к грузовой операции')),
        'norm_hours':(f'Норматив стоянки — {row.norm_hours:g} ч','Согласовать срок завершения операции')}
    if pd.isna(row.station_rate):
        factors['station_rate']=('Нет закрытых стоянок станции','Уточнить очередь на подачу')
    return [factors[k] for k in row.factors.split('|')]


def build(day):
    try:
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError
    except ValueError:
        raise SystemExit('Укажите дату в формате ГГГГ-ММ-ДД.') from None
    s = pd.read_csv(ROOT/'results'/'scores.csv.gz',dtype={'wagon_number':str})
    d = s[s.day.eq(day)]
    if d.empty:
        raise SystemExit(f'В scores.csv.gz нет данных за {day}.')
    records=[]
    for r in d.itertuples():
        explanation=explain(r)
        records.append(dict(wagon=r.wagon_number,station=r.station_name,client=r.client_name,
            arr=r.arr,model=r.rank_model,rules=r.rank_rules,id=r.stay_id,
            reasons=[x[0] for x in explanation],action=explanation[0][1],hours=round(r.excess,1),
            outcome='Сверх нормы' if r.excess>0 else 'В норме',stage=r.late_stage))
    template = (ROOT / 'dispatcher.html.tmpl').read_text(encoding='utf-8')
    # Экранируем начало HTML-тегов внутри встроенных данных, включая </script>.
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    page = template.replace('{{DAY}}', day).replace('{{RECORDS}}', payload)
    dest = ROOT / 'demo' / f'Браво_Диспетчер_{day}.html'
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(page.encode('utf-8'))
    print(dest)
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('day',nargs='?',default='2025-11-17')
    build(p.parse_args().day)

