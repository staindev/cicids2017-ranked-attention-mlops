"""Adapt local MLflow artifact paths after moving the project; do not alter run metrics."""
import sqlite3
from src.common import ROOT
p=ROOT/'tracking.db'
with sqlite3.connect(p) as conn:
 for table,column,pk in [('runs','artifact_uri','run_uuid'),('experiments','artifact_location','experiment_id')]:
  for key,uri in conn.execute(f'SELECT {pk},{column} FROM {table}').fetchall():
   if uri and '/mlruns/' in uri:
    new=str(ROOT/'mlruns'/uri.split('/mlruns/',1)[1])
    conn.execute(f'UPDATE {table} SET {column}=? WHERE {pk}=?',(new,key))
print('Updated MLflow local storage paths; metrics unchanged.')
