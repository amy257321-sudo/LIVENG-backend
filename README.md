# LIVENG Backend

## 프로젝트 소개
사용자의 주변 환경을 인식하고 상황에 맞는 영어 회화 학습을 제공하는 LIVENG 앱의 백엔드입니다.

## 개발 환경
- Python
- FastAPI
- SQLite
- SQLAlchemy
- YOLO

## 주요 기능
- 회원가입 및 로그인
- 공간 인식 및 상황별 영어 회화 연동
- AI 음성 회화 및 피드백 연동
- 사용자별 학습 기록 관리
- 날짜별 대화 기록 조회
- 연속 학습일 관리

## 실행 방법

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

API 문서: `http://localhost:8000/docs`

전체 서비스 실행을 위해서는 AI 서버 연동 및 추가 환경 설정이 필요합니다.

## 개발 담당
- 이이솔 (Backend)
