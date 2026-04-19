import os
import mlflow.sklearn
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# ---------------------------------------------------------
# 1. MLflow Tracking & Model Registry 설정
# ---------------------------------------------------------
# MLflow 서버 주소를 환경 변수에서 가져오거나 기본값(localhost)을 사용합니다.
# 실무에서는 인프라 환경(K8s, Docker)에 따라 URI가 변하므로 getenv 사용이 권장됩니다.
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(tracking_uri)

app = FastAPI(
    title="Iris Classifier API", 
    description="MLflow Model Registry의 Production 모델을 서빙하는 API입니다.",
    version="1.0"
)

# 글로벌 변수로 모델을 선언하여 모든 엔드포인트에서 접근 가능하게 합니다.
model = None

# [이벤트 핸들러] 서버 시작 시 모델을 미리 로드하여 응답 속도를 최적화합니다.
@app.on_event("startup")
def load_model():
    global model
    try:
        # 'production' 에일리어스(Alias)가 지정된 최신 모델을 로드합니다.
        # 이 방식은 모델이 업데이트되어도 코드 수정 없이 새로운 모델을 서빙할 수 있게 해줍니다.
        model_uri = "models:/iris_classifier@production"
        model = mlflow.sklearn.load_model(model_uri)
        print(f"✅ 모델 로드 성공: {model_uri}")
    except Exception as e:
        # 모델 로드 실패 시 서버 로그에 에러를 남깁니다. (Registry 이름 확인 필요)
        print(f"❌ 모델 로드 실패: {str(e)}")

# ---------------------------------------------------------
# 2. API 입력 데이터 검증 구조 (Pydantic)
# ---------------------------------------------------------
class IrisInput(BaseModel):
    """
    사용자로부터 받을 데이터 규격을 정의합니다.
    입력값의 타입 체크 및 누락 여부를 FastAPI가 자동으로 검증합니다.
    """
    sepal_length: float # 꽃받침 길이
    sepal_width: float  # 꽃받침 너비
    petal_length: float # 꽃잎 길이
    petal_width: float  # 꽃잎 너비

# 모델 예측값(0, 1, 2)을 실제 레이블로 변환하기 위한 리스트
iris_classes = ["setosa", "versicolor", "virginica"]

# ---------------------------------------------------------
# 3. API 엔드포인트 (Endpoints)
# ---------------------------------------------------------

@app.get("/", summary="헬스 체크")
def health_check():
    """서버 상태와 현재 로드된 모델 정보를 확인합니다."""
    return {
        "status": "online", 
        "model_source": "mlflow_model_registry",
        "target_alias": "production"
    }

@app.post("/predict", summary="붓꽃 품종 예측")
def predict(data: IrisInput):
    """
    전달받은 4가지 특징(Features)을 바탕으로 품종을 예측합니다.
    - input: IrisInput 객체
    - output: 예측 클래스 번호, 클래스명, 클래스별 확률 분포
    """
    # 1. 전처리: Pydantic 객체에서 값을 추출하여 Scikit-learn 모델이 인식하는 2차원 numpy 배열로 변환
    features = np.array([[
        data.sepal_length, 
        data.sepal_width,
        data.petal_length, 
        data.petal_width
    ]])

    # 2. 추론(Inference): 로드된 모델을 사용해 예측 수행
    # model.predict()는 배열을 반환하므로 첫 번째 요소([0])를 가져옵니다.
    prediction = model.predict(features)[0]
    
    # 3. 확률 계산: 각 클래스에 속할 확률(Probability)을 계산하고 리스트 형식으로 변환
    probability = model.predict_proba(features)[0].tolist()

    # 4. 결과 반환: JSON 형태로 자동 직렬화되어 클라이언트에 전달됩니다.
    return {
        "prediction": int(prediction),        # 예측 인덱스
        "class_name": iris_classes[prediction], # 실제 품종명
        "probability": probability             # 각 클래스별 확률 [p1, p2, p3]
    }