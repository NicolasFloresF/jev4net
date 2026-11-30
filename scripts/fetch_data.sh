#!/usr/bin/env bash
# Download the public data used by optbench.
#
#   bash scripts/fetch_data.sh repetita     # REPETITA topologies + 5 traffic matrices each (GitHub, ~7 MB)
#   bash scripts/fetch_data.sh aslib        # ASlib scenarios MIP-2016, SAT11-INDU, CSP-2010, MAXSAT12-PMS (GitHub)
#   bash scripts/fetch_data.sh all
#
# Optional data you add by hand (not reachable from every network):
#   SNDlib native-format instances  -> data/sndlib/*.txt   (http://sndlib.zib.de; task arg sndlib_dir)
#   SNDlib-MIPs / Distributional MIPLIB MPS files -> any folder, then `optbench label --mps-dir <folder>`
#   Starlink TLEs (CelesTrak GROUP=starlink, 3-line format) -> task arg tle_file for leo_association
#   Azure Packing Trace 2020 VM types as CSV (columns core,memory) -> task arg vm_types_csv
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=https://raw.githubusercontent.com
# Pinning the upstream commits whose files the paper's sweep used (checked byte for byte).
REPETITA_COMMIT=9426854a948663a363b8afaad1417e95b188ec4d
ASLIB_COMMIT=551b22beef8df17de59286b4822ef720e0aa4d6f

repetita() {
  mkdir -p data/repetita
  local base=$RAW/svissicchio/Repetita/$REPETITA_COMMIT/data/2016TopologyZooUCL_inverseCapacity
  for t in Getnet Netrail Padi Abilene Sprint Eenet Nsfnet Compuserve HiberniaUk Nordu2010 Spiralight Peer1 Rhnet \
           Goodnet Ans Aarnet Noel Savvis Marnet Quest Atmnet BtEurope Xeex Agis Karen Vinaren Integra Darkstrand \
           Biznet Janetbackbone Digex Bics Arnes NetworkUsa Cwix Myren Geant2012 Renater2010 Sanet Bellcanada Uunet \
           Surfnet Iris Cesnet201006 Garr201112 Garr201201 Internode Uninett2011 Sinet Switch; do
    curl -fsS -o "data/repetita/$t.graph" "$base/$t.graph" || { echo "skip $t"; continue; }
    for i in 0000 0001 0002 0003 0004; do
      curl -fsS -o "data/repetita/$t.$i.demands" "$base/$t.$i.demands" || rm -f "data/repetita/$t.$i.demands"
    done
  done
  echo "repetita: $(ls data/repetita/*.graph | wc -l) topologies"
}

aslib() {
  for s in MIP-2016 SAT11-INDU CSP-2010 MAXSAT12-PMS; do
    mkdir -p "data/aslib/$s"
    for f in description.txt algorithm_runs.arff feature_values.arff cv.arff; do
      curl -fsS -o "data/aslib/$s/$f" "$RAW/coseal/aslib_data/$ASLIB_COMMIT/$s/$f" || echo "miss $s/$f"
    done
  done
}

case "${1:-all}" in
  repetita) repetita ;;
  aslib) aslib ;;
  all) repetita; aslib ;;
  *) echo "usage: $0 [repetita|aslib|all]"; exit 1 ;;
esac
