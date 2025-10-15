from typing import Union
import random
import numpy as np
import pandas as pd


class MyLineReg:
    """
    Линейная регрессия с поддержкой SGD, L1/L2/ElasticNet регуляризации

    Параметры
        n_iter:
            число итераций обучения

        learning_rate:
            число или функция lr(iter), вычисляющая скорость обучения

        metric:
            'mae' | 'mse' | 'rmse' | 'mape' | 'r2' | None

        reg:
            'l1' | 'l2' | 'elasticnet' | None

        l1_coef, l2_coef:
            коэффициенты регуляризации

        sgd_sample:
            размер батча (int) или доля [0.0, 1.0]; None — весь датасет

        random_state:
            сид для выборки батчей

    Атрибуты
        weights:
            вектор весов; bias в weights[0]
        metric_score:
            последнее значение выбранной метрики
    """

    def __init__(self,
                 n_iter: int = 100,
                 learning_rate: Union[int, float] = 0.1,
                 metric: Union[str, None] = None,
                 reg: str = None,
                 l1_coef: float = 0,
                 l2_coef: float = 0,
                 sgd_sample: Union[int, float, None] = None,
                 random_state: int = 42
                 ) -> None:
        if isinstance(learning_rate, (int, float)):
            self.learning_rate = float(learning_rate)
        else:
            self.learning_rate = learning_rate

        self.n_iter = n_iter
        self.weights = None

        self.metric = metric
        self.metric_score = None

        self.reg = reg
        self.l1_coef = l1_coef
        self.l2_coef = l2_coef

        self.sgd_sample = sgd_sample
        self.random_state = random_state

    def __str__(self):
        return f"MyLineReg class: n_iter={self.n_iter}, learning_rate={self.learning_rate}"

    @staticmethod
    def _add_bias(X: pd.DataFrame) -> np.ndarray:
        """Добавляет столбец единиц (bias) к матрице признаков"""
        X_np = X.to_numpy(dtype=float, copy=False)
        n_samples = X_np.shape[0]
        return np.c_[np.ones((n_samples, 1)), X_np]

    def fit(self, X: pd.DataFrame, y: pd.Series, verbose: int = 0) -> None:
        """Обучает модель методом SGD с возможной регуляризацией"""
        random.seed(self.random_state)

        X_np = self._add_bias(X)
        y_np = np.asarray(y, dtype=float)

        n_samples, n_features = X_np.shape

        if self.weights is None:
            self.weights = np.ones(n_features, dtype=float)

        for i in range(1, self.n_iter + 1):
            #Вычисляем батч данных для SGD, если он не указан, то берём все сэмплы
            if self.sgd_sample is None:
                sample_rows_idx = np.arange(n_samples)
            else:
                if isinstance(self.sgd_sample, float):
                    batch_size = int(round(n_samples * self.sgd_sample))
                else:
                    batch_size = self.sgd_sample
                batch_size = max(1, min(n_samples, batch_size))
                sample_rows_idx = random.sample(range(n_samples), batch_size)

            #Подмножество данных X_np, но ссылаются на строки из памяти переменной X_np
            X_batch = X_np[sample_rows_idx]
            y_batch = y_np[sample_rows_idx]

            #Вычисление градиента Loss функции на батче
            y_pred_batch = X_batch @ self.weights
            err_batch = y_pred_batch - y_batch
            gradients = (2 / X_batch.shape[0]) * (X_batch.T @ err_batch)

            #Регуляризация
            if self.reg:
                reg_terms = {
                    "l1": self.lasso,
                    "l2": self.ridge,
                    "elasticnet": lambda: self.lasso() + self.ridge()
                }
                reg_func = reg_terms.get(self.reg)
                if reg_func:
                    gradients += reg_func()

            #Обновление весов
            learning_rate = self.learning_rate(i) if callable(self.learning_rate) else self.learning_rate
            self.weights = self.weights - (learning_rate * gradients)

            #Логирование лосса и метрик
            if verbose and (i % verbose == 0 or i == 1):
                #Предсказание модели на всём датасете для метрик и лосса
                y_pred = np.dot(X_np, self.weights)
                loss = np.mean((y_pred - y_np) ** 2)

                if self.metric:
                    self.calc_metrics(y_pred=y_pred, y_true=y_np)
                tag = "start" if i == 1 else str(i)
                if self.metric_score is not None:
                    print(f"{tag} | loss: {loss :.2f} | {self.metric}: {self.metric_score:.2f}")
                else:
                    print(f"{tag} | loss: {loss:.2f}")

        #Обновление метрик в конце обучения
        if self.metric:
            final_pred = X_np @ self.weights
            self.calc_metrics(y_pred=final_pred, y_true=y_np)

    def predict(self, X: pd.DataFrame):
        """Предсказание модели на основе переданных признаков"""
        X_np = self._add_bias(X)
        if not self.weights is None:
            return X_np @ self.weights

    def get_weights(self) -> np.ndarray:
        """Возвращает веса модели без bias"""
        return self.weights[1:]

    def calc_metrics(self, y_pred: np.ndarray, y_true: np.ndarray):
        """Вычисляет выбранную метрику и сохраняет результат"""
        metrics = {
            "mae": lambda: np.mean(np.abs(y_true - y_pred)),
            "mse": lambda: np.mean((y_true - y_pred) ** 2),
            "rmse": lambda: np.sqrt(np.mean((y_true - y_pred) ** 2)),
            "mape": lambda: 100 * np.mean(np.abs((y_true - y_pred) / y_true)),
            "r2": lambda: 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
        }
        metric_func = metrics.get(self.metric)
        self.metric_score = metric_func() if metric_func else None

    def get_best_score(self):
        """Возвращает последнее вычисленное значение метрик."""
        return self.metric_score

    def lasso(self):
        """Возвращает градиент L1-регуляризации"""
        grad = np.zeros_like(self.weights)
        grad[1:] = self.l1_coef * np.sign(self.weights[1:])
        return grad

    def ridge(self):
        """Возвращает градиент L2-регуляризации"""
        grad = np.zeros_like(self.weights)
        grad[1:] = 2 * self.l2_coef * self.weights[1:]
        return grad
