def severity(score: float) -> str:
    if score >= 0.85: return "Critical"
    if score >= 0.65: return "High"
    if score >= 0.35: return "Medium"
    return "Normal"

def fuse(network_attack, endpoint_attack, network_confidence, endpoint_confidence):
    network_value = network_confidence if network_attack else 0.05
    endpoint_value = endpoint_confidence if endpoint_attack else 0.05
    score = min(0.99, network_value * 0.55 + endpoint_value * 0.45)
    return round(score, 3), severity(score)
