
def get_pesticide_recommendation(class_label):
    pesticide_map = {
        0: "No pesticide needed — natural/harmless sound.",
        1: "Recommended: Carbaryl or Imidacloprid for beetle control.",
        2: "Recommended: Malathion or Neem oil for locust management."
    }
    return pesticide_map.get(class_label, "Unknown class — no recommendation available.")
