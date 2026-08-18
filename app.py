from flask import Flask, render_template, request
import pandas as pd
import joblib
import os


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# LOAD TRAINED RANDOM FOREST MODEL
# ============================================================

# app.py is inside:
# studentperformdataset/backend/
#
# The model is inside:
# studentperformdataset/

project_folder = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

model_path = os.path.join(
    project_folder,
    "student_random_forest.pkl"
)


# Check whether model exists

if not os.path.exists(model_path):

    raise FileNotFoundError(
        "Trained model not found at:\n"
        + model_path
    )


# Load model

model = joblib.load(model_path)

print("Random Forest model loaded successfully!")

print("Model path:")
print(model_path)


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# PREDICTION
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        # ----------------------------------------------------
        # GET VALUES FROM FRONTEND
        # ----------------------------------------------------

        study_hours = float(
            request.form["study_hours"]
        )

        attendance = float(
            request.form["attendance"]
        )

        sleep_hours = float(
            request.form["sleep_hours"]
        )

        internet_usage = float(
            request.form["internet_usage"]
        )

        assignments_completed = float(
            request.form["assignments_completed"]
        )

        previous_score = float(
            request.form["previous_score"]
        )

        exam_score = float(
            request.form["exam_score"]
        )


        # ----------------------------------------------------
        # BASIC VALIDATION
        # ----------------------------------------------------

        if study_hours < 0:

            return render_template(
                "index.html",
                error="Study hours cannot be negative."
            )


        if attendance < 0 or attendance > 100:

            return render_template(
                "index.html",
                error="Attendance must be between 0 and 100."
            )


        if sleep_hours < 0:

            return render_template(
                "index.html",
                error="Sleep hours cannot be negative."
            )


        if internet_usage < 0:

            return render_template(
                "index.html",
                error="Internet usage cannot be negative."
            )


        if assignments_completed < 0:

            return render_template(
                "index.html",
                error="Assignments completed cannot be negative."
            )


        if previous_score < 0 or previous_score > 100:

            return render_template(
                "index.html",
                error="Previous score must be between 0 and 100."
            )


        if exam_score < 0 or exam_score > 100:

            return render_template(
                "index.html",
                error="Exam score must be between 0 and 100."
            )


        # ----------------------------------------------------
        # CREATE INPUT DATAFRAME
        # ----------------------------------------------------

        student_data = pd.DataFrame({

            "study_hours": [
                study_hours
            ],

            "attendance": [
                attendance
            ],

            "sleep_hours": [
                sleep_hours
            ],

            "internet_usage": [
                internet_usage
            ],

            "assignments_completed": [
                assignments_completed
            ],

            "previous_score": [
                previous_score
            ],

            "exam_score": [
                exam_score
            ]

        })


        # ----------------------------------------------------
        # MAKE PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            student_data
        )[0]


        # ----------------------------------------------------
        # PREDICTION PROBABILITY
        # ----------------------------------------------------

        probabilities = model.predict_proba(
            student_data
        )[0]


        probability_data = []

        for class_name, probability in zip(
            model.classes_,
            probabilities
        ):

            probability_data.append({

                "class_name": str(
                    class_name
                ),

                "probability": round(
                    probability * 100,
                    2
                )

            })


        # ----------------------------------------------------
        # SEND RESULT TO FRONTEND
        # ----------------------------------------------------

        return render_template(

            "index.html",

            prediction=str(
                prediction
            ),

            probabilities=probability_data,

            study_hours=study_hours,

            attendance=attendance,

            sleep_hours=sleep_hours,

            internet_usage=internet_usage,

            assignments_completed=
                assignments_completed,

            previous_score=previous_score,

            exam_score=exam_score

        )


    except ValueError:

        return render_template(

            "index.html",

            error=(
                "Please enter valid numeric "
                "values in all fields."
            )

        )


    except Exception as e:

        return render_template(

            "index.html",

            error=(
                "Prediction error: "
                + str(e)
            )

        )


# ============================================================
# RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    print(
        "\n=========================================="
    )

    print(
        " STUDENT PLACEMENT PREDICTION SYSTEM"
    )

    print(
        "=========================================="
    )

    print(
        "Random Forest model loaded."
    )

    print(
        "Starting Flask server..."
    )

    print(
        "Open: http://127.0.0.1:5000"
    )

    print(
        "==========================================\n"
    )

    app.run(
        debug=True
    )