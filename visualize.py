import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("dataset/student_data.csv", sep=';')

# Chart 1: Study Time vs G3
plt.figure()
plt.scatter(data['studytime'], data['G3'])
plt.xlabel("Study Time")
plt.ylabel("Final Grade")
plt.title("Study Time vs Performance")
plt.savefig("static/chart.png")

# Chart 2: Absences vs G3
plt.figure()
plt.scatter(data['absences'], data['G3'])
plt.xlabel("Absences")
plt.ylabel("Final Grade")
plt.title("Absences vs Performance")
plt.savefig("static/chart2.png")

print("Charts generated!")