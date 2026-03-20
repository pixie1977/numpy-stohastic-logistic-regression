import numpy as np
import matplotlib.pyplot as plt
from logistic_regression_sgd import LogisticRegressionSGD

# Генерация синтетических данных для бинарной классификации
np.random.seed(42)  # Для воспроизводимости

# Класс 0: центр в (2, 2)
X_class0 = np.random.randn(50, 2) + [2, 2]
y_class0 = np.zeros(50)

# Класс 1: центр в (6, 6)
X_class1 = np.random.randn(50, 2) + [6, 6]
y_class1 = np.ones(50)

# Объединяем данные
X = np.vstack([X_class0, X_class1])
y = np.hstack([y_class0, y_class1])

# Перемешиваем данные
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# Разделение на обучающую и тестовую выборки (80/20)
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# Создание и обучение модели
model = LogisticRegressionSGD(
    learning_rate=0.1,
    max_iter=1000,
    tol=1e-4,
    random_state=42
)

print("Обучение модели...")
model.fit(X_train, y_train)
print("Модель обучена!")

# Предсказания
y_pred_proba = model.predict_proba(X_test)
y_pred = model.predict(X_test)

# Оценка качества
accuracy = model.score(X_test, y_test)
print(f"\nТочность на тестовой выборке: {accuracy:.3f}")
print(f"Веса модели: w1={model.coef_[0]:.3f}, w2={model.coef_[1]:.3f}")
print(f"Смещение (intercept): {model.intercept_:.3f}")

# Визуализация результатов
plt.figure(figsize=(12, 5))

# График 1: Исходные данные
plt.subplot(1, 2, 1)
plt.scatter(X_class0[:, 0], X_class0[:, 1],
            c='red', label='Класс 0', alpha=0.7)
plt.scatter(X_class1[:, 0], X_class1[:, 1],
            c='blue', label='Класс 1', alpha=0.7)
plt.title('Исходные данные')
plt.xlabel('Признак X1')
plt.ylabel('Признак X2')
plt.legend()
plt.grid(True, alpha=0.3)

# График 2: Результаты классификации
plt.subplot(1, 2, 2)
# Отображаем предсказания
for i in range(len(X_test)):
    color = 'blue' if y_pred[i] == 1 else 'red'
    # круг — правильно, квадрат — ошибка
    marker = 'o' if y_test[i] == y_pred[i] else 's'
    plt.scatter(X_test[i, 0], X_test[i, 1], c=color, marker=marker, alpha=0.7)

# Граница принятия решения: w1*x1 + w2*x2 + b = 0
# x2 = -(w1*x1 + b) / w2
w1, w2 = model.coef_
b = model.intercept_
x1_line = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 100)
x2_line = -(w1 * x1_line + b) / w2

plt.plot(x1_line, x2_line, 'k-', linewidth=2, label='Граница решений')
plt.title(f'Результаты классификации\nТочность: {accuracy:.3f}')
plt.xlabel('Признак X1')
plt.ylabel('Признак X2')
plt.legend(['Граница решений', 'Ошибки', 'Класс 0', 'Класс 1'])
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Пример предсказания для нового объекта
new_sample = np.array([[4.0, 5.0]])
prob = model.predict_proba(new_sample)[0]
pred = model.predict(new_sample)[0]
print(f"\nПример предсказания для нового объекта {new_sample[0]}:")
print(f"Вероятность принадлежности к классу 1: {prob:.3f}")
print(f"Предсказанная метка: {pred} ({'Класс 1' if pred == 1 else 'Класс 0'})")
