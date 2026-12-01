import numpy as np
from sklearn.linear_model import LinearRegression

study_hours_x = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
])

exam_marks_y = np.array([
    30,
    40,
    50,
    60,
    70
])

model = LinearRegression()
model.fit(study_hours_x, exam_marks_y)

print("coefficient", model.coef_)
print("intercept", model.intercept_)

new_student = np.array([
    [6]
])
prediction = model.predict(new_student)

print(prediction)