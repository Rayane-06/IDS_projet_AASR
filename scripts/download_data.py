"""Télécharge les CSV « Processed Traffic Data for ML Algorithms » de CSE-CIC-IDS2018
depuis le bucket S3 public officiel (AWS Open Data Registry).

Source : Sharafaldin, Lashkari, Ghorbani, « Toward Generating a New Intrusion Detection
Dataset and Intrusion Traffic Characterization », ICISSP 2018.
https://registry.opendata.aws/cse-cic-ids2018/
"""
import argparse
import pathlib
import urllib.parse
import urllib.request

BUCKET = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/"
PREFIX = "Processed Traffic Data for ML Algorithms/"

# Le fichier du mardi 20/02 (DDoS LOIC-HTTP) pèse 4 Go et possède 4 colonnes
# supplémentaires (Flow ID, IPs, ports source) : il est exclu par défaut.
FILES = [
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",   # FTP/SSH brute force
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",    # DoS GoldenEye / Slowloris
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",      # DoS SlowHTTPTest / Hulk
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",   # DDoS LOIC-UDP / HOIC
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",    # Web : BF, XSS, SQLi
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",      # Web : BF, XSS, SQLi
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",   # Infiltration
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",    # Infiltration
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",      # Botnet (Ares)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = out / f
        if dest.exists() and dest.stat().st_size > 0:
            print("déjà présent :", f)
            continue
        url = BUCKET + urllib.parse.quote(PREFIX + f)
        print("téléchargement :", f, flush=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    print("terminé")


if __name__ == "__main__":
    main()
