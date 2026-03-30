from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')    

@app.route('/predict', methods=['POST'])
def predict():
    try:
        studytime = float(request.form['studytime'])
        absences = float(request.form['absences'])
        g1 = float(request.form['g1'])
        g2 = float(request.form['g2'])

        # Convert marks from 30 scale → 20 scale
        g1 = (g1 / 30) * 20
        g2 = (g2 / 30) * 20

        input_data = np.array([[studytime, absences, g1, g2]])

        # Prediction
        prediction = model.predict(input_data)
        result = "Pass ✅" if prediction[0] == 1 else "Fail ❌"

        # Confidence
        prob = model.predict_proba(input_data)[0][1]
        confidence = round(prob * 100, 2)

        # Risk Level
        risk = "High Risk" if absences > 10 else "Low Risk"

        # Category
        avg = (g1 + g2) / 2
        if avg < 8:
            category = "Weak Student"
        elif avg < 14:
            category = "Average Student"
        else:
            category = "Excellent Student"

        # 🔥 DETAILED DAILY STUDY PLAN
        if category == "Weak Student":
            study_plan = [
                "🕗 8:00 - 9:00 → Revise basic concepts (focus on weak subjects)",
                "🕘 9:00 - 10:00 → Practice simple questions",
                "🕙 10:00 - 11:00 → Take a break + light revision",
                "🕚 11:00 - 1:00 → Study difficult topics with full focus",
                "🕐 1:00 - 2:00 → Lunch + rest",
                "🕑 2:00 - 4:00 → Solve previous year papers",
                "🕓 4:00 - 5:00 → Break / relax",
                "🕔 5:00 - 7:00 → Practice numericals / writing",
                "🕗 8:00 - 9:00 → Quick revision of whole day",
                "📵 Avoid mobile distractions",
                "👨‍🏫 Ask teacher/friends for help regularly"
            ]

        elif category == "Average Student":
            study_plan = [
                "🕗 8:00 - 9:00 → Revise previous topics",
                "🕘 9:00 - 11:00 → Study new concepts",
                "🕚 11:00 - 12:00 → Practice questions",
                "🕐 1:00 - 2:00 → Break",
                "🕑 2:00 - 4:00 → Solve moderate-level problems",
                "🕓 5:00 - 6:00 → Revise weak areas",
                "🕖 7:00 - 8:00 → Mock test practice",
                "🕘 9:00 - 9:30 → Quick revision",
                "📈 Focus on consistency",
                "📚 Improve weak subjects gradually"
            ]

        else:  # Excellent Student
            study_plan = [
                "🕗 8:00 - 9:00 → Quick revision",
                "🕘 9:00 - 11:00 → Advanced topics study",
                "🕚 11:00 - 12:00 → Problem solving",
                "🕐 1:00 - 2:00 → Break",
                "🕑 2:00 - 3:30 → Practice high-level questions",
                "🕓 4:00 - 5:00 → Work on weak areas",
                "🕖 7:00 - 8:00 → Mock tests / timed practice",
                "🕘 9:00 - 9:30 → Revision",
                "🏆 Aim for top scores",
                "📊 Maintain performance consistency"
            ]

        # What-if Analysis
        if prediction[0] == 0:
            improved_g2 = g2
            while improved_g2 <= 20:
                test_input = np.array([[studytime, absences, g1, improved_g2]])
                if model.predict(test_input)[0] == 1:
                    break
                improved_g2 += 1

            suggestion = f"If you improve your G2 score, you can PASS."
        else:
            suggestion = "Maintain your current performance."

        return render_template('result.html',
                               prediction=result,
                               confidence=confidence,
                               risk=risk,
                               category=category,
                               suggestion=suggestion,
                               study_plan=study_plan)

    except:
        return "Error in input!"

if __name__ == "__main__":
    app.run(debug=True)