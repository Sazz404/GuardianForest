import json
from flask import Flask, request, jsonify, send_from_directory
from data_source import get_data
from detect import detect, score
from geo import mask_to_geojson

app = Flask(__name__, static_folder="static")


@app.route("/")
def home():
    return send_from_directory("static", "index.html")


@app.route("/detect")
def run_detect():
    mode = request.args.get("mode", "synthetic")
    t_sar = float(request.args.get("t_sar", 2.0))
    t_ndvi = float(request.args.get("t_ndvi", 0.25))

    ndvi_b, ndvi_a, sar_b, sar_a, truth, bbox = get_data(mode)
    masks = detect(ndvi_b, ndvi_a, sar_b, sar_a, t_sar, t_ndvi)

    out = {"bbox": bbox, "layers": {}, "metrics": {}}
    for name, m in masks.items():
        out["layers"][name] = mask_to_geojson(m, bbox)
        if truth is not None:
            out["metrics"][name] = score(m, truth)
    if truth is not None:
        out["layers"]["truth"] = mask_to_geojson(truth, bbox)
    return jsonify(out)


if __name__ == "__main__":
    app.run(debug=True)
