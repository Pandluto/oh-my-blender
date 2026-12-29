"""Draw three independently moving layers. Ground truth comes from the drawing transforms."""
import json
import math
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from blender2dkits import review
from blender2dkits.review.cli import main
from blender2dkits.review._track_report import aligned, comparison_picks
from blender2dkits.review._track_curves import axis, number
from blender2dkits.review._track_images import font, system_label_font, tile


def report_cases():
    for q, values in [("scale", [.993, 1.406]), ("x", [836, 934]), ("y", [1240, 1240]),
                      ("y", [0.2, 6.8]), ("rot", [-.12, .37])]:
        lo, hi, marks = axis(values, q)
        margin = .0499 * (max(values)-min(values))
        assert lo <= min(values)-margin and hi >= max(values)+margin
        assert 4 <= len(marks) <= 6 and lo <= marks[0] <= marks[-1] <= hi
        labels = [number(mark, q) for mark in marks]
        assert len(set(labels)) == len(marks) and all("e" not in text for text in labels)
    candidates = [dict(element=e, seconds=t, rms_px=r) for e,t,r in [
        ("a",.20,10), ("a",.21,9), ("b",.22,8), ("a",.60,7), ("b",.43,6), ("c",.80,5)]]
    picks = comparison_picks(candidates, 4)
    assert [p["element"] for p in picks] == ["a","b","c","a"]
    assert all(abs(p["seconds"]-q["seconds"]) >= .15 for i,p in enumerate(picks) for q in picks[:i])
    # Zoom wholly inside a footprint. The crop window itself is not an element edge.
    image = np.zeros((80,120,3), np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[5:-5,5:-5] = 1
    assert np.asarray(tile(image, mask, "#ffc755", (30,20,60,40))).max() == 0
    shot = SimpleNamespace(cfg={}, specs={"stand": {"label": "台座"}})
    with patch("blender2dkits.review._track_images.system_candidates", return_value=[]), redirect_stderr(StringIO()) as log:
        system_label_font.cache_clear()
        font(shot, 24)
        font(shot, 17)
        assert len(log.getvalue().splitlines()) == 1 and "system CJK font" in log.getvalue()
        system_label_font.cache_clear()


def texture(rng, low, high):
    image = rng.integers(low, high, (114,154), dtype=np.uint8)
    for _ in range(85):
        x,y = rng.integers([0,0], [154,114])
        cv2.circle(image,(x,y),rng.integers(2,8),int(rng.integers(low,high)),-1)
    return cv2.GaussianBlur(image,(3,3),0)


def fixture(root):
    rng = np.random.default_rng(831)
    original, redraw = [texture(rng,25,196) for _ in range(2)]
    faint = texture(rng,113,138)
    specs = [dict(name="type",label="White strokes",preset="bright-text",dilate=9),
             dict(name="disc",label="Patterned tile",preset="object",region={"rect":[38,151,98,70]}),
             dict(name="grain",label="Faint print",preset="flat-texture",sigma=5,
                  region={"polygon":[[236,149],[329,149],[329,214],[236,214]]})]
    cfg = dict(anchor=10,elements=specs,active_rows=[4,260],active_cols=[6,372])
    truth = {}
    for side,fps,origin,count in (("source",24,10,10),("recreation",36,25,15)):
        cfg[side] = dict(directory=side,pattern="img{:03d}.png",range=[origin,origin+count-1],fps=fps,origin=origin)
        (root/side).mkdir()
        for i in range(count):
            # Two exposures of the same pose followed by continuous independent motion.
            p = max(0,i-1)*24/fps
            layers = []
            glyph = np.zeros((256,366),np.uint8)
            cv2.putText(glyph,"H7E",(24,93),cv2.FONT_HERSHEY_SIMPLEX,2.4,255,8)
            tile = np.zeros_like(glyph)
            alpha = {4:.35,5:.70,6:1.,7:1.}.get(i,0.)
            tile[129:243,12:166] = cv2.addWeighted(original,1-alpha,redraw,alpha,0)
            grain = np.full_like(glyph,125)
            grain[120:234,207:361] = faint
            tr = {}
            for k,(name,image,centre) in enumerate((("type",glyph,(96,65)),("disc",tile,(87,186)),("grain",grain,(280,182)))):
                rot = (.53,-.71,.32)[k]*p
                scale = 1+(.009,-.007,.006)[k]*p
                mat = cv2.getRotationMatrix2D(centre,-rot,scale)
                mat[:,2] += np.array(((1.9,-.5),(-.7,.9),(.5,-.8))[k])*p
                tr[name] = mat
                warped = cv2.warpAffine(image,mat,(366,256),borderMode=cv2.BORDER_REPLICATE)
                if i==3:
                    warped = cv2.blur(warped,(5,1))
                layers.append(warped)
            frame = layers[2].copy()
            for layer in layers[:2]:
                frame[layer>0] = layer[layer>0]
            frame = np.pad(frame,((4,4),(6,6)),constant_values=0)
            f = origin+i
            assert cv2.imwrite(str(root/side/f"img{f:03d}.png"),frame)
            truth[side,f] = tr
    return cfg,truth


def check_redraw(root, truth):
    def gray(f):
        return cv2.imread(str(root/"source"/f"img{f:03d}.png"),0)[4:260,6:372]

    def similarity(a,b):
        return float(np.corrcoef(a.ravel(),b.ravel())[0,1])

    def pose(f):
        return np.vstack((truth["source",f]["disc"], [0,0,1]))

    def warped(f, matrix):
        return cv2.warpAffine(gray(f),matrix[:2],(366,256))[160:202,56:115]

    # The replacement remains recognizable in its neighbour at the known motion.
    # Its interior has lost the anchor pattern entirely.
    target = gray(17)[160:202,56:115]
    local = similarity(warped(16,pose(17) @ np.linalg.inv(pose(16))),target)
    anchor = similarity(warped(10,pose(17)),target)
    assert local > .95 and abs(anchor) < .25, (local,anchor)
    print(f"TRACK redraw correlation neighbour {local:.4f}, anchor {anchor:.4f}")


def run(root):
    report_cases()
    root.mkdir(parents=True)
    cfg,truth = fixture(root)
    check_redraw(root,truth)
    path = root/"shot.json"
    path.write_text(json.dumps(cfg))
    init = root/"starter.json"
    assert main(["track","--init","--source",str(root/"source"),"--recreation",str(root/"recreation"),
                 "--recreation-fps","36","--out",str(init)]) == 0
    draft = json.loads(init.read_text())
    def sharpness(f):
        image = cv2.imread(str(root/"source"/f"img{f:03d}.png"),0)
        return cv2.Laplacian(image,cv2.CV_32F).var()
    assert draft["source"]["range"] == [10,19] and draft["recreation"]["fps"] == 36
    assert draft["anchor"] == max(range(10,20),key=sharpness) and list(root.glob("starter_frames_*.jpg"))
    packet = root/"packet"
    assert main(["track",str(path),"--masks","--out",str(packet)]) == 0
    assert {f.name for f in packet.iterdir()} == {"masks.jpg"}
    report = review.track(path,packet)
    tracks = json.loads((packet/"tracks.json").read_text())
    for image in ["curves.png","masks.jpg","overlay.jpg","compare.jpg"]:
        with Image.open(packet/image) as im:
            if image == "curves.png":
                assert im.width >= 1800 and im.height >= 300*len(cfg["elements"])
            elif image == "masks.jpg":
                assert im.width >= 1280
            elif image == "overlay.jpg":
                assert im.width >= 2*640
            else:
                assert im.width >= 640
            im.verify()
    for side in ("source","recreation"):
        rows = tracks[side]
        first = cfg[side]["origin"]
        errs = []
        for name,centre in tracks["centres"].items():
            g = tracks["gates"][side][name]
            absolute = .45 if name == "grain" else .75
            assert np.isclose(g["gate"],min(absolute,.8*g["base_cc"]))
            assert rows[str(first+1)][name]["method"] == "hold"
            assert rows[str(first+3)][name], "blurred exposure was never measured"
            for f,frame in rows.items():
                row = frame[name]
                if not row:
                    continue
                assert row["cc"] >= g["gate"] and row["seed"]
                if name!="type":
                    assert row["audit_cc"] >= (.45 if name=="grain" else .60)
                mat = truth[side,int(f)][name]
                expected = mat @ [*centre,1]
                err = (abs(row["scale"]/math.hypot(*mat[:,0])-1)*100,
                       abs(row["rot"]-math.degrees(math.atan2(*mat[::-1,0]))),
                       math.dist(expected,(row["x"],row["y"])))
                assert np.all(np.array(err)<[1.3,.8,1.5]), (side,f,name,err)
                errs.append(err)
        assert all(rows[str(first+i)]["disc"] is None for i in (6,7))
        assert rows[str(first+8)]["disc"]
        print(f"TRACK {side} {len(errs)}/{len(rows)*3} accepted. Max scale %, deg, px {np.max(errs,axis=0)}")
    recreated = {int(f):r for f,r in tracks["recreation"].items()}
    assert aligned(recreated,"disc",30.5) is None and aligned(recreated,"disc",31) is None
    assert aligned(recreated,"disc",32.5) is None and aligned(recreated,"disc",33)
    expected = sum(bool(row["disc"] and aligned(recreated,"disc",25+(int(f)-10)*1.5)) for f,row in tracks["source"].items())
    assert report["comparison"]["disc"]["count"] == expected
    del cfg["recreation"]
    path.write_text(json.dumps(cfg))
    result = review.track(path,root/"source_only")
    assert result["comparison"]=={} and (root/"source_only/curves.png").is_file()
    assert json.loads((root/"source_only/tracks.json").read_text())["source"] == tracks["source"]
    # The outer stationary pixels can pass the direct gate despite a redrawn
    # interior. Only the independent footprint veto should remove this row.
    tile = cfg["elements"][1]
    cfg["elements"] = [dict(tile, support={"all":True}, absolute_cc=.35, audit_min=None,
                            audit_reason="Control for the independent audit test")]
    path.write_text(json.dumps(cfg))
    review.track(path,root/"loose")
    loose = json.loads((root/"loose/tracks.json").read_text())["source"]["16"]["disc"]
    assert loose and loose["cc"] >= .35 and loose["audit_cc"] < .60, loose
    cfg["elements"][0]["audit_min"] = .60
    path.write_text(json.dumps(cfg))
    review.track(path,root/"checked")
    assert json.loads((root/"checked/tracks.json").read_text())["source"]["16"]["disc"] is None
    cfg["elements"][0]["region"] = {"rect":[999,999,5,5]}
    path.write_text(json.dumps(cfg))
    try:
        review.track(path)
    except ValueError as exc:
        assert "disc" in str(exc) and "empty mask" in str(exc) and "region" in str(exc)
    else:
        raise AssertionError("empty anchor mask accepted")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run(Path(directory)/"tracking")
