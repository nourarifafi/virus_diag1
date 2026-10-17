class ClinicalPredictor:
    """Utilise un modèle DÉJÀ ENTRAÎNÉ pour produire un diagnostic."""

    def __init__(self, model, seuil=0.5):
        if not hasattr(model, "predict"):
            raise TypeError("Le modèle doit avoir une méthode predict().")
        self.model = model
        self.seuil = seuil

    def diagnose(self, patient_data):
        prediction = self.model.predict(patient_data)
        # Si le modèle renvoie un tableau, on prend la première valeur
        if hasattr(prediction, "__len__"):
            prediction = prediction[0]
        return "Infecté" if prediction >= self.seuil else "Sain"
