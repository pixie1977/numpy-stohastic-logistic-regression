import numpy as np
from typing import Optional, Tuple


class LogisticRegressionSGD:
    """
    Класс логистической регрессии с обучением методом стохастического градиентного спуска (SGD).

    Поддерживает бинарную классификацию.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 0.0001,
        random_state: Optional[int] = None
    ):
        """
        Инициализация модели.

        :param learning_rate: Скорость обучения.
        :param max_iter: Максимальное количество итераций.
        :param tol: Критерий остановки по изменению функции потерь.
        :param random_state: Сид для воспроизводимости.
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.coef_: Optional[np.ndarray] = None  # веса модели
        self.intercept_: float = 0.0  # смещение
        self.n_features_in_: int = 0  # количество признаков
        self._is_fitted = False

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Вычисляет сигмоиду от входного значения.

        :param z: Входное значение.
        :return: Сигмоида от z.
        """
        # Ограничиваем значения z для числовой стабильности
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def _validate_input(self, X: np.ndarray,
                        y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Валидация и преобразование входных данных.

        :param X: Матрица признаков.
        :param y: Вектор целевых значений (опционально при предсказании).
        :return: Проверенные данные.
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if y is not None:
            y = np.array(y)
            if y.ndim == 2:
                y = y.ravel()
            # Проверка на бинарные метки
            unique_labels = np.unique(y)
            if len(unique_labels) != 2:
                raise ValueError(
                    "Модель поддерживает только бинарную классификацию.")
            # Преобразуем метки в {0, 1}
            y = np.where(y == unique_labels[0], 0, 1)

        return X, y if y is not None else X

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionSGD':
        """
        Обучает модель на данных.

        :param X: Матрица признаков.
        :param y: Вектор целевых значений.
        :return: self
        """
        X, y = self._validate_input(X, y)

        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        # Инициализация параметров
        if self.random_state is not None:
            np.random.seed(self.random_state)
        self.coef_ = np.random.normal(0, 0.01, n_features)
        self.intercept_ = 0.0

        prev_loss = float('inf')

        for i in range(self.max_iter):
            # Случайный порядок обхода объектов
            indices = np.random.permutation(n_samples)

            for j in indices:
                xi = X[j]  # вектор признаков одного объекта
                yi = y[j]  # целевое значение

                # Предсказание
                z = np.dot(xi, self.coef_) + self.intercept_
                y_pred = self._sigmoid(z)

                # Градиенты
                db = (y_pred - yi)
                dw = db * xi

                # Обновление параметров
                self.coef_ -= self.learning_rate * dw
                self.intercept_ -= self.learning_rate * db

            # Критерий остановки по функции потерь
            y_pred_full = self._sigmoid(
                np.dot(X, self.coef_) + self.intercept_)
            loss = self._log_loss(y, y_pred_full)

            if abs(prev_loss - loss) < self.tol:
                break

            prev_loss = loss

        self._is_fitted = True
        return self

    def _log_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Вычисляет логарифмическую функцию потерь (log loss).

        :param y_true: Истинные метки.
        :param y_pred: Предсказанные вероятности.
        :return: Значение функции потерь.
        """
        # Избегаем log(0) - вводим минимальное "машинное эпсилон"
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        # Вычисляем бинарную кросс-энтропию
        return -np.mean(y_true * np.log(y_pred) +
                        (1 - y_true) * np.log(1 - y_pred))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказывает вероятности принадлежности к классам.

        :param X: Матрица признаков.
        :return: Вероятности положительного класса.
        """
        if not self._is_fitted:
            raise RuntimeError("Модель не обучена. Вызовите метод fit.")

        X, _ = self._validate_input(X)
        z = np.dot(X, self.coef_) + self.intercept_
        return self._sigmoid(z)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказывает метки классов.

        :param X: Матрица признаков.
        :return: Вектор предсказанных меток.
        """
        return (self.predict_proba(X) >= 0.5).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Вычисляет точность модели.

        :param X: Матрица признаков.
        :param y: Истинные метки.
        :return: Точность (accuracy).
        """
        return np.mean(self.predict(X) == y)
