"""Shared diabetic retinopathy pipeline used by both training and the API.

Keeping preprocessing, model definition and calibration in one package
guarantees the deployed model sees exactly the same input transform it was
trained on (train/serve parity).
"""

CLASS_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
GRADE_CODES = ["Level 0", "Level 1", "Level 2", "Level 3", "Level 4"]
REFERABLE_GRADE = 2
