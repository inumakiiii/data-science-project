"""Repeat source acquisition into a NEW folder; never overwrite frozen inputs."""
from pathlib import Path
from urllib.request import Request,urlopen
from datetime import datetime,timezone
import argparse,hashlib,io,json,zipfile
parser=argparse.ArgumentParser()
parser.add_argument('--output',required=True,help='New, empty destination directory')
args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
sources=[('A','https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset','https://raw.githubusercontent.com/SUKHMAN-SINGH-1612/Data-Science-Projects/main/Hotel%20Reservations%20Cancellation%20Prediction/Hotel%20Reservations.csv'),('B','https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand','https://api.kaggle.com/v1/datasets/download/jessemostipak/hotel-booking-demand')]
records=[]
for name,page,url in sources:
    reply=urlopen(Request(url,headers={'User-Agent':'Kaggle/1.7.4'}),timeout=60);data=reply.read()
    if name=='B':
        archive=zipfile.ZipFile(io.BytesIO(data));member=next(n for n in archive.namelist() if Path(n).name=='hotel_bookings.csv');data=archive.read(member)
    path=out/f'{name}.csv';path.write_bytes(data)
    records.append({'dataset':name,'source_page':page,'download_url':url,'final_download_url':reply.url,'acquired_at_utc':datetime.now(timezone.utc).isoformat(),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
(out/'manifest.json').write_text(json.dumps(records,indent=2));print(json.dumps(records,indent=2))
