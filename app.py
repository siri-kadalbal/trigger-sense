from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = YOLO("best.pt")

TRIGGER_RULES = {
    # 🔴 HIGH TRIGGER — enhance cigarette taste or strongly conditioned
    "coca_cola": {
        "level": "high",
        "reason": "Caffeinated drinks are strongly conditioned smoking cues and enhance cigarette taste",
        "category": "caffeinated beverage",
        "advice": "Try sparkling water or herbal tea instead"
    },
    "coffee": {
        "level": "high",
        "reason": "Coffee is the strongest food-based conditioned smoking trigger due to habitual pairing",
        "category": "caffeinated beverage",
        "advice": "Switch to decaf or tea during early cessation"
    },
    "alcohol": {
        "level": "high",
        "reason": "Alcohol lowers inhibition and directly enhances cigarette taste via dopamine",
        "category": "alcohol",
        "advice": "Avoid drinking during early cessation — this is the highest relapse risk"
    },

    # 🟡 MEDIUM TRIGGER — post-meal ritual or sugar/fat association
    "pizza": {
        "level": "medium",
        "reason": "High-fat savory meals are associated with post-meal smoking rituals",
        "category": "high-fat meal",
        "advice": "Take a short walk after eating to break the post-meal ritual"
    },
    "boba_tea": {
        "level": "medium",
        "reason": "Caffeine content and sugar spike overlap with craving triggers",
        "category": "caffeinated beverage",
        "advice": "Try a caffeine-free version or fruit tea"
    },
    "fried_chicken": {
        "level": "medium",
        "reason": "High-fat fast foods are more frequently craved by smokers per cessation research",
        "category": "high-fat meal",
        "advice": "Pair with vegetables to reduce the craving spike"
    },

    # 🟢 LOW TRIGGER — Duke study showed these make cigarettes taste worse
    "chicken": {
        "level": "low",
        "reason": "Lean protein is not associated with smoking cues and supports cessation",
        "category": "lean protein",
        "advice": "Good choice — high protein meals reduce overall craving intensity"
    },
    "milk": {
        "level": "low",
        "reason": "Duke University research found dairy products make cigarettes taste unpleasant",
        "category": "dairy",
        "advice": "Dairy is actively helpful during cessation — keep it up"
    },
    "fruits": {
        "level": "low",
        "reason": "Fruits and vegetables were shown by Duke research to worsen cigarette taste",
        "category": "fruit/vegetable",
        "advice": "Vitamin C from fruit also replenishes what nicotine depletes"
    },
    "vegetables": {
        "level": "low",
        "reason": "High-fiber vegetables reduce hunger and the urge to smoke",
        "category": "fruit/vegetable",
        "advice": "Carrots and celery are especially good as oral substitutes"
    },
}

LEVEL_PRIORITY = {"high": 3, "medium": 2, "low": 1}

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/tool")
def tool():
    return render_template("tool.html")


@app.route("/why-quit")
def why_quit():
    return render_template("why-quit.html")


@app.route("/resources")
def resources():
    return render_template("resources.html")


@app.route("/game")
def game():
    return render_template("game.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    file.save("temp.jpg")

    results = model("temp.jpg")
    detections = []

    for box in results[0].boxes:
        label = results[0].names[int(box.cls)]
        confidence = float(box.conf)
        if confidence > 0.5 and label in TRIGGER_RULES:
            detections.append(label)

    if not detections:
        return jsonify({
            "foods_detected": [],
            "trigger_level": "none",
            "reason": "No trigger foods detected in this image",
            "advice": "Keep noting what you eat — pairing awareness with cessation strategies supports long-term quit success.",
        })

    top = max(detections, key=lambda f: LEVEL_PRIORITY[TRIGGER_RULES[f]["level"]])
    rule = TRIGGER_RULES[top]
    return jsonify({
        "foods_detected": detections,
        "trigger_level": rule["level"],
        "reason": rule["reason"],
        "advice": rule["advice"],
    })

if __name__ == "__main__":
    app.run(debug=True)
