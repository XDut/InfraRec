"""Read the official sample TIFFs and calculate whole-image band statistics.
No asset detection, geolocation output or damage prediction. Sample-only audit."""
from pathlib import Path
import sys, zipfile, json, base64
import numpy as np
from rasterio.io import MemoryFile
R=Path(__file__).resolve().parent
def extract(path):
    stats=[]; first=None
    with zipfile.ZipFile(path) as z:
        names=sorted(n for n in z.namelist() if "/examples/S2L2A/" in n and n.endswith(".tif"))
        if not names: raise ValueError("No S2L2A examples in archive")
        for i,n in enumerate(names):
            with MemoryFile(z.read(n)) as mem:
                with mem.open() as d:
                    a=d.read(masked=True)
                    if d.count!=12 or d.shape!=(224,224): raise ValueError("Unexpected shape")
                    if np.ma.getmaskarray(a).any(): raise ValueError("Masked example: review missing values first")
                    ar=np.asarray(a,dtype="<i2")
                    # Use only whole-tile statistics; do not expose coordinates or spatial features.
                    means=ar.astype(np.float64).mean(axis=(1,2)).tolist()
                    stdev=ar.astype(np.float64).std(axis=(1,2)).tolist()
                    stats.append({"sample":i+1,"bands":12,"pixels_per_band":int(ar.shape[1]*ar.shape[2]),"means":means,"std":stdev})
                    if first is None:
                        # Store an unordered sample of raw pixels for browser parity, preserving band values.
                        # Permutation removes spatial order; whole tile statistics remain exact.
                        arr=ar.reshape(12,-1)
                        perm=np.random.default_rng(314).permutation(arr.shape[1])
                        first={"bands":12,"pixels":arr.shape[1],"raw":base64.b64encode(arr[:,perm].tobytes()).decode()}
    (R/"image_audit.json").write_text(json.dumps({"samples":stats,"scope":"Aggregate raw Sentinel-2 sample band summaries. Not a learned vision encoder, not matched to Japanese recovery, no damage labels."},indent=2))
    (R/"image_sample.json").write_text(json.dumps(first,separators=(",",":")))
    print("Processed",len(stats),"12-band sample images")
if __name__=="__main__": extract(sys.argv[1])
