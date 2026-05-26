def calculate_risk(confidence, prediction):

    if prediction == "Malignant":

        if confidence > 0.85:
            return "High Risk"

        elif confidence > 0.60:
            return "Moderate Risk"

        else:
            return "Low Risk"

    return "Safe"