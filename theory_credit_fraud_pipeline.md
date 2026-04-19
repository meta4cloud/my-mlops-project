# 신용카드 사기 탐지 파이프라인 — 기본 이론

> `credit_fraud_pipeline.py` 를 이해하는 데 필요한 핵심 개념을 순서대로 정리합니다.

---

## 목차

1. [지도 학습과 이진 분류](#1-지도-학습과-이진-분류)
2. [데이터 분할 — Train / Test Split](#2-데이터-분할--train--test-split)
3. [클래스 불균형](#3-클래스-불균형)
4. [데이터 전처리](#4-데이터-전처리)
5. [Scikit-learn Pipeline & ColumnTransformer](#5-scikit-learn-pipeline--columntransformer)
6. [랜덤 포레스트 (RandomForest)](#6-랜덤-포레스트-randomforest)
7. [모델 평가 지표](#7-모델-평가-지표)
8. [Data Leakage (데이터 누수)](#8-data-leakage-데이터-누수)
9. [모델 직렬화 — joblib](#9-모델-직렬화--joblib)

---

## 1. 지도 학습과 이진 분류

### 지도 학습 (Supervised Learning)
정답 레이블(y)이 있는 데이터를 이용해 입력(X) → 출력(y) 관계를 학습하는 방식.

```
학습 단계 : 모델이 (X_train, y_train) 으로 패턴을 학습
예측 단계 : 학습된 모델이 새로운 X_test 를 보고 y_pred 를 출력
```

### 이진 분류 (Binary Classification)
출력이 **두 가지 클래스** 중 하나인 문제.

| 클래스 | 의미 | 코드 내 값 |
|--------|------|-----------|
| 0 | 정상 거래 | `is_fraud = 0` |
| 1 | 사기 거래 | `is_fraud = 1` |

---

## 2. 데이터 분할 — Train / Test Split

모델이 **학습에 사용하지 않은 데이터**로 성능을 측정해야 실제 성능을 신뢰할 수 있음.

```
전체 데이터
├── Train set (80%) : 모델 학습에 사용
└── Test  set (20%) : 성능 평가에만 사용 (학습 중 절대 보지 않음)
```

### 코드에서 사용한 옵션

```python
train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

| 옵션 | 의미 |
|------|------|
| `test_size=0.2` | 전체의 20%를 테스트셋으로 분리 |
| `stratify=y` | 분할 후에도 사기 비율을 원본과 동일하게 유지 (불균형 데이터에서 필수) |
| `random_state=42` | 동일한 분할 결과를 재현하기 위한 난수 고정값 |

---

## 3. 클래스 불균형

### 개념
실제 사기 거래는 전체의 1~5% 수준으로, 정상 거래에 비해 극히 적음.

```
정상 거래 : ████████████████████████████████████████ 97%
사기 거래 : ██ 3%
```

### 왜 문제인가
- 아무것도 사기로 예측하지 않아도 Accuracy = 97%
- 모델이 다수 클래스(정상)만 외워버리는 현상 발생

### 대응 방법 (코드에서 사용)

| 방법 | 설명 | 코드 내 사용 |
|------|------|-------------|
| `class_weight="balanced"` | 소수 클래스에 더 높은 가중치 부여 | `RandomForestClassifier(class_weight="balanced")` |
| `class_weight="balanced_subsample"` | 각 트리 학습 시마다 동적으로 가중치 재계산 | 4번째 실험에 사용 |
| `stratify=y` | 분할 시 클래스 비율 유지 | `train_test_split(..., stratify=y)` |

---

## 4. 데이터 전처리

모델은 숫자만 이해하므로, 원시 데이터를 모델에 맞는 형태로 변환해야 함.

### 4-1. 결측값 처리 — SimpleImputer

데이터에 빠진 값(NaN)이 있을 때 대체값을 채우는 작업.

| 전략 | 설명 | 사용 대상 |
|------|------|-----------|
| `strategy="median"` | 중앙값으로 대체 (이상치에 강건) | 수치형 컬럼 |
| `strategy="constant", fill_value="missing"` | 고정 문자열로 대체 | 범주형 컬럼 |

### 4-2. 수치형 정규화 — StandardScaler

수치 컬럼들의 **스케일을 통일**해 특정 컬럼이 모델에 과도한 영향을 주지 않도록 함.

```
변환 공식 : z = (x - 평균) / 표준편차
결과 : 평균 = 0, 표준편차 = 1 인 분포로 변환
```

예시) `amount`(0~10,000원)와 `hour`(0~23)의 스케일 차이를 제거.

### 4-3. 범주형 인코딩 — OneHotEncoder

문자열 카테고리를 0/1 숫자 벡터로 변환.

```
merchant_category    →    online  grocery  gas_station
"online"          →       1       0        0
"grocery"         →       0       1        0
"gas_station"     →       0       0        1
```

| 옵션 | 의미 |
|------|------|
| `handle_unknown="ignore"` | 학습 시 보지 못한 카테고리는 모두 0으로 처리 |
| `sparse_output=False` | 결과를 밀집 행렬(numpy array)로 반환 |

---

## 5. Scikit-learn Pipeline & ColumnTransformer

### Pipeline
여러 처리 단계를 **하나의 객체로 묶어** 순서대로 실행하는 도구.

```python
Pipeline(steps=[
    ("imputer", SimpleImputer()),   # 1단계: 결측값 처리
    ("scaler",  StandardScaler()),  # 2단계: 정규화
])
```

- `fit()` 호출 시 각 단계가 순서대로 fit → transform
- `predict()` 호출 시 전처리 → 예측을 자동으로 연결
- 전처리와 모델을 하나로 묶어 **배포·저장이 간단**해짐

### ColumnTransformer
컬럼 타입에 따라 **다른 전처리를 병렬로 적용**하는 도구.

```
입력 데이터
├── 수치형 컬럼 (amount, hour, ...) → numeric_transformer (Imputer → Scaler)
└── 범주형 컬럼 (merchant_category, ...) → categorical_transformer (Imputer → OneHot)
                                        ↓
                              결과를 가로로 합쳐 반환
```

```python
ColumnTransformer(transformers=[
    ("num", numeric_transformer,     numeric_features),
    ("cat", categorical_transformer, categorical_features),
])
```

### 전체 파이프라인 구조

```
pipe = Pipeline([
    ("preprocessor", ColumnTransformer),   # 전처리
    ("classifier",   RandomForestClassifier),  # 모델
])

pipe.fit(X_train, y_train)   # 전처리 fit + 모델 학습 한 번에 수행
pipe.predict(X_test)         # 전처리 transform + 예측 한 번에 수행
```

---

## 6. 랜덤 포레스트 (RandomForest)

### 의사결정 트리 (Decision Tree) — 기초

데이터를 조건으로 분기해 예측하는 트리 구조 모델.

```
amount > 500?
├── Yes → hour < 6?
│         ├── Yes → 사기 (1)
│         └── No  → 정상 (0)
└── No  → 정상 (0)
```

### 앙상블과 배깅 (Bagging)
단일 트리는 과적합(overfitting)에 취약 → 여러 트리를 만들어 **다수결**로 예측.

```
트리 1 예측: 사기(1)
트리 2 예측: 정상(0)   →  다수결  →  사기(1)  [2:1]
트리 3 예측: 사기(1)
```

- 각 트리는 **무작위로 샘플링된 데이터 부분집합**으로 학습 (Bagging)
- 각 분기에서 **무작위로 선택된 특성 부분집합**만 사용 → 트리 다양성 확보

### 주요 파라미터 (코드에서 실험한 5가지)

| 파라미터 | 의미 | 작을수록 | 클수록 |
|----------|------|---------|--------|
| `n_estimators` | 트리 개수 | 빠르지만 불안정 | 느리지만 안정적 |
| `max_depth` | 트리 최대 깊이 | 과소적합 위험 | 과적합 위험 (`None`=제한 없음) |
| `min_samples_split` | 분기에 필요한 최소 샘플 수 | 과적합 위험 | 과소적합 위험 |
| `class_weight` | 클래스별 가중치 | — | — |

### 과적합 vs 과소적합

```
과소적합 (Underfitting)   적절한 적합   과적합 (Overfitting)
train_acc ≈ test_acc      train_acc > test_acc (소폭)   train_acc >> test_acc
둘 다 낮음                둘 다 높음                    train만 높음
```

코드의 출력 형식 `test_acc / train_acc` 비교로 과적합 여부를 판별할 수 있음.

---

## 7. 모델 평가 지표

### 혼동 행렬 (Confusion Matrix)

```
                  예측: 정상(0)   예측: 사기(1)
실제: 정상(0)       TN              FP  (정상을 사기로 오탐)
실제: 사기(1)       FN  (사기를 놓침)   TP
```

| 약어 | 의미 |
|------|------|
| TP (True Positive)  | 사기를 사기로 올바르게 탐지 |
| TN (True Negative)  | 정상을 정상으로 올바르게 분류 |
| FP (False Positive) | 정상인데 사기로 잘못 판단 (오탐) |
| FN (False Negative) | 사기인데 정상으로 놓침 (미탐) — 가장 위험 |

### Accuracy (정확도)

```
Accuracy = (TP + TN) / 전체
```

- **문제점**: 불균형 데이터에서 사기를 전혀 탐지 못해도 높게 나옴.
- 코드에서 기록하지만, 최고 모델 선택 기준으로는 사용하지 않음.

### Precision & Recall

```
Precision (정밀도) = TP / (TP + FP)  → "사기라고 예측했을 때 맞을 확률"
Recall    (재현율) = TP / (TP + FN)  → "실제 사기를 얼마나 잡아냈나"
```

- 사기 탐지에서는 **Recall이 더 중요** (사기를 놓치면 큰 손해)
- 두 지표는 트레이드오프 관계: 임계값을 낮추면 Recall↑, Precision↓

### F1-Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

Precision과 Recall의 조화평균. 불균형 데이터에서 accuracy보다 신뢰성 높음.

### ROC-AUC

- **ROC 곡선**: 분류 임계값을 0~1로 바꿔가며 FPR(x축) vs TPR(y축)을 그린 곡선
- **AUC**: ROC 곡선 아래 넓이 (0.5 = 무작위 수준, 1.0 = 완벽)
- 임계값과 무관하게 모델의 **전반적인 사기 탐지 능력**을 측정
- 코드에서 최고 모델 선택 기준으로 사용

```
AUC 해석
0.9 ~ 1.0 : 우수
0.8 ~ 0.9 : 양호
0.7 ~ 0.8 : 보통
0.5 ~ 0.7 : 미흡
```

### classification_report 해석 (코드 출력 예시)

```
              precision  recall  f1-score  support
정상(0)          0.99     0.98      0.98     9700
사기(1)          0.72     0.81      0.76      300
accuracy                           0.97    10000
```

---

## 8. Data Leakage (데이터 누수)

### 개념
테스트셋의 정보가 학습 과정에 **의도치 않게 흘러들어가** 실제보다 성능이 좋아 보이는 현상.

### 전처리 fit에서 발생하는 누수

```python
# 잘못된 코드 (누수 발생)
scaler = StandardScaler()
scaler.fit(X)          # 테스트셋 포함 전체 데이터로 평균·분산 계산
X_train_scaled = scaler.transform(X_train)
X_test_scaled  = scaler.transform(X_test)
# → 테스트셋의 통계가 훈련에 영향을 미침

# 올바른 코드
scaler = StandardScaler()
scaler.fit(X_train)    # 훈련셋만으로 통계 계산
X_train_scaled = scaler.transform(X_train)
X_test_scaled  = scaler.transform(X_test)  # 훈련셋 기준으로 변환
```

### 이 코드에서 발생했던 누수 (버그 1)
여러 실험이 동일한 `preprocessor` 객체를 공유 → 첫 번째 `fit()` 이후 통계가 고정되어 이후 실험들이 첫 번째 실험의 통계값으로 전처리됨.

**수정**: 루프마다 `numeric_transformer`, `categorical_transformer`, `preprocessor`를 새로 생성.

---

## 9. 모델 직렬화 — joblib

### 개념
학습된 모델 객체를 **파일로 저장**하고 나중에 불러오는 것.

```python
# 저장
joblib.dump(pipe, "model/pipeline_n100_dfull.pkl")

# 불러오기
pipe = joblib.load("model/pipeline_n100_dfull.pkl")
pipe.predict(new_data)  # 다시 학습 없이 즉시 예측 가능
```

### sklearn Pipeline 저장 시 장점
전처리 단계(Scaler, Encoder의 fit 결과)까지 모두 함께 저장됨.
→ 새 데이터 예측 시 별도 전처리 코드 없이 `pipe.predict(X)` 한 줄로 처리 가능.

### `.pkl` 파일 관리 시 주의사항
- 모델 파일은 수십~수백 MB가 될 수 있으므로 git에 직접 커밋하지 않음.
- DVC(Data Version Control) 로 원격 저장소(Google Drive 등)에 업로드해 버전 관리.

---

## 전체 흐름 요약

```
CSV 파일
  │
  ▼
1. 데이터 로드 & 탐색 (X, y 분리)
  │
  ▼
2. Train / Test 분할 (stratify=y 로 비율 유지)
  │
  ▼
3. 컬럼 타입 분류 (수치형 / 범주형)
  │
  ▼
4. 파라미터 조합 5가지 반복 실험
  │   ├── 전처리 파이프라인 생성 (루프마다 새 인스턴스)
  │   │     ├── 수치형: Imputer(median) → StandardScaler
  │   │     └── 범주형: Imputer(constant) → OneHotEncoder
  │   ├── 전체 Pipeline 생성 (전처리 + RandomForest)
  │   ├── fit(X_train, y_train) 으로 학습
  │   ├── accuracy, roc_auc 계산 및 저장
  │   └── .pkl 파일로 모델 저장
  │
  ▼
5. roc_auc 기준 최고 모델 선택
  │
  ▼
6. 최고 모델 상세 평가 (classification_report, ROC-AUC)
  │
  ▼
7. 예제 데이터 예측
```
