from pathlib import Path
import json
from datetime import datetime, date
from collections import defaultdict, Counter
from bisect import bisect_left
import pandas as pd
import numpy as np
from source_io import fetch

TARGET = 'conditional_pass_or_closure'
ID_COL = 'inspection_id'
TIME_COL = 'date'
FEATURES = ['postal_code','latitude','longitude','inspection_month','inspection_day_of_week','facility_name_frequency','prior_inspection_count','prior_positive_count','prior_positive_rate','days_since_last_inspection','last_prior_status_positive','prior_closure_count','cold_start']
OUTPUT_COLUMNS = [ID_COL, TIME_COL, TARGET] + FEATURES
REQUIRED_SOURCE_COLUMNS = ['inspection_id','date','facility_status','inspection_type','name','address','postal_code','latitude','longitude']
POSITIVE_STATUSES = {'CONDITIONAL PASS','CONDITIONA PASS','CONDITIIONAL PASS','CONDITONAL PASS','CLOSURE'}
NEGATIVE_STATUSES = {'PASS'}
BASE_URL = 'https://data.sf.gov/resource/5tti-66ds.json'

def _bounded(value):
    return str(value)[:4000]

def _norm_text(value):
    if value is None:
        return ''
    text = str(value).strip()
    if text.lower() in {'nan','none','null'}:
        return ''
    return ' '.join(text.split())

def _norm_upper(value):
    return _norm_text(value).upper()

def _norm_status(value):
    return _norm_upper(value)

def _parse_date(value):
    text = _norm_text(value)
    if not text:
        return None
    try:
        return datetime.strptime(text[:10], '%Y-%m-%d').date()
    except ValueError:
        parsed = pd.to_datetime(text, errors='coerce')
        if pd.isna(parsed):
            return None
        return parsed.date()

def _parse_float(value):
    text = _norm_text(value)
    if not text:
        return float('nan')
    try:
        return float(text)
    except ValueError:
        return float('nan')

def _split_for_date(day):
    if day is None:
        return None
    if date(2020,1,1) <= day < date(2022,1,1):
        return 'train'
    if date(2022,1,15) <= day < date(2023,1,1):
        return 'eval'
    if date(2023,1,15) <= day < date(2024,1,1):
        return 'holdout'
    return None

def _label_for_status(status):
    if status in NEGATIVE_STATUSES:
        return 0, 0
    if status == 'CLOSURE':
        return 1, 1
    if status in POSITIVE_STATUSES:
        return 1, 0
    return None, None

def _first_nonempty(rows, key):
    for row in rows:
        text = _norm_text(row.get(key))
        if text:
            return text
    return ''

def _first_float(rows, key):
    for row in rows:
        value = _parse_float(row.get(key))
        if not pd.isna(value):
            return value
    return float('nan')

def _field_error(message, headers, missing, selected):
    return _bounded(message + '. Selected source member: ' + str(selected) + '. Observed headers: ' + str(headers) + '. Missing names: ' + str(missing) + '.')

def _require(checks, name, observed, expected, passed):
    checks.append({'check': name, 'observed': observed, 'expected': expected, 'passed': bool(passed)})
    if not passed:
        raise AssertionError(_bounded('Source check failed: ' + name + '. Observed: ' + str(observed) + '. Expected: ' + str(expected) + '.'))

def build(output: Path, cache: Path):
    output = Path(output)
    cache = Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    checks = []
    records = []
    page_paths = []
    first_url = BASE_URL + '?$limit=50000'
    first_path = Path(fetch(first_url, cache, 'sf_food_inspections_limit_50000.json'))
    page_paths.append(str(first_path))
    with first_path.open('r', encoding='utf-8') as handle:
        first_data = json.load(handle)
    if isinstance(first_data, dict):
        if 'error' in first_data or 'message' in first_data:
            raise AssertionError(_bounded('Publisher JSON error: ' + str(first_data)))
        first_data = [first_data]
    if not isinstance(first_data, list):
        raise AssertionError(_bounded('Publisher response was not a JSON array.'))
    records = list(first_data)
    if len(first_data) == 50000:
        records = []
        offset = 0
        while True:
            page_url = BASE_URL + '?$limit=5000&$offset=' + str(offset) + '&$order=:id'
            page_path = Path(fetch(page_url, cache, 'sf_food_inspections_offset_' + str(offset).zfill(6) + '.json'))
            page_paths.append(str(page_path))
            with page_path.open('r', encoding='utf-8') as handle:
                page = json.load(handle)
            if isinstance(page, dict):
                if 'error' in page or 'message' in page:
                    raise AssertionError(_bounded('Publisher JSON error: ' + str(page)))
                page = [page]
            if not isinstance(page, list):
                raise AssertionError(_bounded('Publisher page was not a JSON array.'))
            records.extend(page)
            if len(page) < 5000:
                break
            offset += 5000
            if offset > 200000:
                raise AssertionError(_bounded('Pagination exceeded the bounded offset limit.'))
    selected = '; '.join(page_paths)
    headers = sorted({str(key) for row in records if isinstance(row, dict) for key in row.keys()})
    missing = [name for name in REQUIRED_SOURCE_COLUMNS if name not in headers]
    if missing:
        raise AssertionError(_field_error('Required source columns are missing', headers, missing, selected))
    checks.append({'check':'required_source_headers','observed':headers,'expected':'required fields inspection_id, date, facility_status, inspection_type, name, address, postal_code, latitude and longitude are present','passed':len(missing) == 0})
    all_ids = set()
    for row in records:
        if isinstance(row, dict):
            iid = _norm_text(row.get(ID_COL))
            if iid:
                all_ids.add(iid)
    _require(checks, 'raw_json_row_count', len(records), '49,562 rows reported by the publisher count query', len(records) == 49562)
    _require(checks, 'distinct_inspection_id_count', len(all_ids), '16,915 distinct inspection_id values reported by the publisher count query', len(all_ids) == 16915)
    routine_groups = defaultdict(list)
    non_routine_rows = 0
    for row in records:
        if not isinstance(row, dict):
            continue
        if _norm_text(row.get('inspection_type')).lower() != 'routine':
            non_routine_rows += 1
            continue
        iid = _norm_text(row.get(ID_COL))
        if iid:
            routine_groups[iid].append(row)
    routine_row_count = sum(len(group) for group in routine_groups.values())
    checks.append({'check':'non_routine_rows_excluded','observed':{'non_routine_rows':non_routine_rows,'routine_violation_rows':routine_row_count,'raw_rows':len(records)},'expected':'non-routine rows are excluded and non-routine plus routine violation rows account for the raw rows','passed':non_routine_rows + routine_row_count == len(records)})
    _require(checks, 'routine_inspection_id_count', len(routine_groups), '12,861 routine inspection_id values reported by the publisher query', len(routine_groups) == 12861)
    all_routine_rows = []
    status_conflicts = []
    date_conflicts = []
    skipped_missing_key = 0
    skipped_missing_date = 0
    status_counter = Counter()
    unknown_status_counter = Counter()
    for iid, group in routine_groups.items():
        ordered = sorted(group, key=lambda row: (str(row.get('date','')), str(row.get('description','')), str(row.get('violation_observed','')), str(row.get('facility_status',''))))
        statuses = sorted({_norm_status(row.get('facility_status')) for row in ordered if _norm_status(row.get('facility_status'))})
        if len(statuses) > 1:
            status_conflicts.append((iid, statuses))
            continue
        dates = sorted({_parse_date(row.get(TIME_COL)) for row in ordered if _parse_date(row.get(TIME_COL)) is not None})
        if len(dates) > 1:
            date_conflicts.append((iid, [day.isoformat() for day in dates]))
        day = dates[0] if dates else None
        if day is None:
            skipped_missing_date += 1
            continue
        name = _first_nonempty(ordered, 'name')
        address = _first_nonempty(ordered, 'address')
        if not name or not address:
            skipped_missing_key += 1
            continue
        status = statuses[0] if statuses else ''
        label, closure = _label_for_status(status)
        status_counter[status] += 1
        if label is None:
            unknown_status_counter[status] += 1
        name_key = _norm_upper(name)
        address_key = _norm_upper(address)
        all_routine_rows.append({'inspection_id': iid, 'date': day, 'date_str': day.isoformat(), 'status': status, 'label': label, 'closure': closure, 'name_key': name_key, 'address_key': address_key, 'facility_key': name_key + '|' + address_key, 'postal_code': _first_nonempty(ordered, 'postal_code'), 'latitude': _first_float(ordered, 'latitude'), 'longitude': _first_float(ordered, 'longitude')})
    accounted = len(all_routine_rows) + skipped_missing_key + skipped_missing_date
    checks.append({'check':'routine_group_accounting','observed':{'deduped_rows':len(all_routine_rows),'skipped_missing_key':skipped_missing_key,'skipped_missing_date':skipped_missing_date,'routine_groups':len(routine_groups)},'expected':'every routine inspection_id is deduped or explicitly skipped for missing key or date','passed':accounted == len(routine_groups)})
    checks.append({'check':'routine_status_conflict_count','observed':len(status_conflicts),'expected':'0 routine inspection_id values with multiple distinct facility_status values','passed':len(status_conflicts) == 0})
    if status_conflicts:
        raise AssertionError(_field_error('Conflicting routine facility_status values for inspection_id examples: ' + str(status_conflicts[:5]), headers, [], selected))
    checks.append({'check':'routine_date_conflict_count','observed':len(date_conflicts),'expected':'0 routine inspection_id values with multiple distinct inspection dates','passed':len(date_conflicts) == 0})
    if date_conflicts:
        raise AssertionError(_field_error('Conflicting routine date values for inspection_id examples: ' + str(date_conflicts[:5]), headers, [], selected))
    positive_count = sum(1 for row in all_routine_rows if row['label'] == 1)
    _require(checks, 'routine_positive_inspection_count', positive_count, '1,223 routine inspection_id values with documented positive status variants', positive_count == 1223)
    unknown_count = sum(1 for row in all_routine_rows if row['label'] is None)
    checks.append({'check':'unknown_outcomes_not_negative','observed':{'unknown_count':unknown_count,'status_counts':dict(unknown_status_counter)},'expected':'unknown or other statuses are excluded and never converted to negative labels','passed':all(row['label'] is None for row in all_routine_rows if row['status'] not in NEGATIVE_STATUSES and row['status'] not in POSITIVE_STATUSES)})
    final_rows = []
    for row in all_routine_rows:
        if row['label'] is None:
            continue
        split = _split_for_date(row['date'])
        if split is None:
            continue
        copy = dict(row)
        copy['split'] = split
        final_rows.append(copy)
    _require(checks, 'final_population_nonempty', len(final_rows), 'at least one row inside the fixed half-open split windows', len(final_rows) > 0)
    split_counts = Counter(row['split'] for row in final_rows)
    checks.append({'check':'split_row_counts','observed':dict(split_counts),'expected':'train, eval and holdout each nonempty after fixed windows and embargo gaps','passed':all(split_counts.get(name,0) > 0 for name in ['train','eval','holdout'])})
    if not all(split_counts.get(name,0) > 0 for name in ['train','eval','holdout']):
        raise AssertionError(_bounded('A split is empty. Observed split counts: ' + str(dict(split_counts))))
    all_fac_dates = defaultdict(list)
    all_name_dates = defaultdict(list)
    train_records = defaultdict(list)
    for row in all_routine_rows:
        all_fac_dates[row['facility_key']].append(row['date'])
        all_name_dates[row['name_key']].append(row['date'])
        split = _split_for_date(row['date'])
        if split == 'train' and row['label'] is not None:
            train_records[row['facility_key']].append((row['date'], row['label'], row['closure']))
    for values in all_fac_dates.values():
        values.sort()
    for values in all_name_dates.values():
        values.sort()
    train_index = {}
    for key, values in train_records.items():
        values.sort(key=lambda item: item[0])
        train_dates = [item[0] for item in values]
        train_labels = [int(item[1]) for item in values]
        train_closures = [int(item[2]) for item in values]
        positive_prefix = [0]
        closure_prefix = [0]
        for label_value, closure_value in zip(train_labels, train_closures):
            positive_prefix.append(positive_prefix[-1] + (1 if label_value == 1 else 0))
            closure_prefix.append(closure_prefix[-1] + (1 if closure_value == 1 else 0))
        train_index[key] = (train_dates, train_labels, positive_prefix, closure_prefix)
    for row in final_rows:
        facility_dates = all_fac_dates.get(row['facility_key'], [])
        prior_all_count = bisect_left(facility_dates, row['date'])
        name_dates = all_name_dates.get(row['name_key'], [])
        name_frequency = bisect_left(name_dates, row['date'])
        if prior_all_count > 0:
            days_since = (row['date'] - facility_dates[prior_all_count - 1]).days
        else:
            days_since = np.nan
        train_entry = train_index.get(row['facility_key'])
        if train_entry is None:
            prior_labeled_count = 0
            positive_prior = 0
            closure_prior = 0
            last_status = np.nan
        else:
            train_dates, train_labels, positive_prefix, closure_prefix = train_entry
            train_idx = bisect_left(train_dates, row['date'])
            prior_labeled_count = train_idx
            positive_prior = positive_prefix[train_idx]
            closure_prior = closure_prefix[train_idx]
            last_status = train_labels[train_idx - 1] if train_idx > 0 else np.nan
        positive_rate = (float(positive_prior) / float(prior_labeled_count)) if prior_labeled_count > 0 else 0.0
        row['inspection_month'] = int(row['date'].month)
        row['inspection_day_of_week'] = int(row['date'].weekday())
        row['facility_name_frequency'] = int(name_frequency)
        row['prior_inspection_count'] = int(prior_all_count)
        row['prior_positive_count'] = int(positive_prior)
        row['prior_positive_rate'] = float(positive_rate)
        row['days_since_last_inspection'] = float(days_since) if not pd.isna(days_since) else np.nan
        row['last_prior_status_positive'] = float(last_status) if not pd.isna(last_status) else np.nan
        row['prior_closure_count'] = int(closure_prior)
        row['cold_start'] = 1 if prior_all_count == 0 else 0
        row['postal_code'] = row['postal_code'] if row['postal_code'] else np.nan
    output_rows = []
    for row in final_rows:
        record = {ID_COL: row['inspection_id'], TIME_COL: row['date_str'], TARGET: int(row['label'])}
        for feature in FEATURES:
            record[feature] = row[feature]
        output_rows.append(record)
    frame = pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)
    frame = frame.sort_values([TIME_COL, ID_COL], kind='mergesort').reset_index(drop=True)
    checks.append({'check':'output_columns_exact','observed':list(frame.columns),'expected':OUTPUT_COLUMNS,'passed':list(frame.columns) == OUTPUT_COLUMNS})
    if list(frame.columns) != OUTPUT_COLUMNS:
        raise AssertionError(_bounded('Output columns differ from the declared schema. Observed: ' + str(list(frame.columns))))
    target_values = sorted({int(value) for value in frame[TARGET].dropna().unique()})
    checks.append({'check':'target_binary','observed':target_values,'expected':'[0, 1] with no unknown outcome converted to 0','passed':set(target_values).issubset({0,1}) and len(target_values) == 2})
    if not (set(target_values).issubset({0,1}) and len(target_values) == 2):
        raise AssertionError(_bounded('Target is not binary with both classes. Observed: ' + str(target_values)))
    duplicate_count = int(frame[ID_COL].duplicated().sum())
    checks.append({'check':'duplicate_inspection_id_count','observed':duplicate_count,'expected':0,'passed':duplicate_count == 0})
    if duplicate_count != 0:
        raise AssertionError(_bounded('Duplicate inspection_id values in output: ' + str(duplicate_count)))
    train_frame = frame[(frame[TIME_COL] >= '2020-01-01') & (frame[TIME_COL] < '2022-01-01')].copy()
    eval_frame = frame[(frame[TIME_COL] >= '2022-01-15') & (frame[TIME_COL] < '2023-01-01')].copy()
    holdout_frame = frame[(frame[TIME_COL] >= '2023-01-15') & (frame[TIME_COL] < '2024-01-01')].copy()
    assigned = len(train_frame) + len(eval_frame) + len(holdout_frame)
    checks.append({'check':'rows_assigned_to_split_windows','observed':assigned,'expected':len(frame),'passed':assigned == len(frame)})
    if assigned != len(frame):
        raise AssertionError(_bounded('Rows not assigned exactly once to fixed split windows. Observed assigned: ' + str(assigned) + ' of ' + str(len(frame))))
    window_ok = ((train_frame[TIME_COL] >= '2020-01-01').all() and (train_frame[TIME_COL] < '2022-01-01').all() and (eval_frame[TIME_COL] >= '2022-01-15').all() and (eval_frame[TIME_COL] < '2023-01-01').all() and (holdout_frame[TIME_COL] >= '2023-01-15').all() and (holdout_frame[TIME_COL] < '2024-01-01').all())
    checks.append({'check':'split_window_bounds','observed':{'train':[str(train_frame[TIME_COL].min()),str(train_frame[TIME_COL].max())],'eval':[str(eval_frame[TIME_COL].min()),str(eval_frame[TIME_COL].max())],'holdout':[str(holdout_frame[TIME_COL].min()),str(holdout_frame[TIME_COL].max())]},'expected':'train [2020-01-01, 2022-01-01), eval [2022-01-15, 2023-01-01), holdout [2023-01-15, 2024-01-01)','passed':bool(window_ok)})
    if not window_ok:
        raise AssertionError(_bounded('Split window bounds failed.'))
    coverage = {column:int(frame[column].notna().sum()) for column in ['postal_code','latitude','longitude']}
    checks.append({'check':'declared_feature_coverage','observed':coverage,'expected':'postal_code, latitude and longitude each have at least one parsed non-null value; missing values remain missing','passed':all(count > 0 for count in coverage.values())})
    if not all(count > 0 for count in coverage.values()):
        raise AssertionError(_bounded('Declared feature parsing produced an all-missing column. Observed coverage: ' + str(coverage)))
    calendar_ok = frame['inspection_month'].between(1,12).all() and frame['inspection_day_of_week'].between(0,6).all()
    checks.append({'check':'calendar_feature_ranges','observed':{'month_min':int(frame['inspection_month'].min()),'month_max':int(frame['inspection_month'].max()),'day_min':int(frame['inspection_day_of_week'].min()),'day_max':int(frame['inspection_day_of_week'].max())},'expected':'inspection_month 1..12 and inspection_day_of_week 0..6','passed':bool(calendar_ok)})
    if not calendar_ok:
        raise AssertionError(_bounded('Calendar feature range check failed.'))
    count_ok = ((frame['facility_name_frequency'] >= frame['prior_inspection_count']).all() and (frame['prior_closure_count'] <= frame['prior_positive_count']).all() and (frame['prior_positive_count'] <= frame['prior_inspection_count']).all() and (frame['cold_start'] == (frame['prior_inspection_count'] == 0).astype(int)).all() and (frame['prior_positive_rate'].between(0,1).all()))
    checks.append({'check':'prior_history_invariants','observed':{'facility_name_frequency_ge_prior_inspection_count':bool((frame['facility_name_frequency'] >= frame['prior_inspection_count']).all()),'closure_le_positive':bool((frame['prior_closure_count'] <= frame['prior_positive_count']).all()),'positive_le_prior':bool((frame['prior_positive_count'] <= frame['prior_inspection_count']).all()),'cold_start_matches_zero_prior':bool((frame['cold_start'] == (frame['prior_inspection_count'] == 0).astype(int)).all()),'rate_between_zero_one':bool(frame['prior_positive_rate'].between(0,1).all())},'expected':'prior-history counts and cold-start flag are internally consistent','passed':bool(count_ok)})
    if not count_ok:
        raise AssertionError(_bounded('Prior-history invariant check failed.'))
    last_values = {float(value) for value in frame['last_prior_status_positive'].dropna().unique()}
    checks.append({'check':'last_prior_status_binary','observed':sorted(last_values),'expected':'0 or 1 when present; missing when no allowed prior label','passed':last_values.issubset({0.0,1.0})})
    if not last_values.issubset({0.0,1.0}):
        raise AssertionError(_bounded('last_prior_status_positive is not binary. Observed: ' + str(sorted(last_values))))
    days_values = frame['days_since_last_inspection'].dropna()
    checks.append({'check':'days_since_nonnegative','observed':int(len(days_values)),'expected':'nonnegative day counts or missing','passed':bool((days_values >= 0).all())})
    if not (days_values >= 0).all():
        raise AssertionError(_bounded('days_since_last_inspection has negative values.'))
    train_frame.to_csv(output / 'public' / 'train.csv', index=False, na_rep='')
    eval_frame.to_csv(output / 'public' / 'eval.csv', index=False, na_rep='')
    holdout_frame.to_csv(output / 'private' / 'holdout.csv', index=False, na_rep='')
    return checks
