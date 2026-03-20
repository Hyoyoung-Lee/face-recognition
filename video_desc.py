import cv2, dlib # OpenCV : 이미지 작업  /  dlib : face detection, face recognition
import numpy as np # numpy : 연산
import matplotlib.pyplot as plt # pyplot : 시각화
import matplotlib.patches as patches # matplotlib.patches : 시각화에서 사각형 그리기
import matplotlib.patheffects as path_effects # matplotlib.patheffects : 시각화에서 텍스트 효과

# 조금 전 프로젝트에서 (matrix_face_recognition.ipynb) 저장된 얼굴 인코딩 불러오기
  # allow_pickle=True : numpy 배열을 파이썬 객체로 불러올 때 필요한 옵션
  # .item() : 딕셔너리 형태로 불러오기
descs = np.load('img/descs.npy', allow_pickle=True).item() 

# 얼굴 탐지 모델
detector = dlib.get_frontal_face_detector() 
# 얼굴 랜드마크 탐지 모델
sp = dlib.shape_predictor('models/shape_predictor_68_face_landmarks.dat') 
# 얼굴 인식 모델 (벡터)
facerec = dlib.face_recognition_model_v1('models/dlib_face_recognition_resnet_model_v1.dat')


# 두 가지 함수 - 1. 얼굴 찾는 함수, 2. 얼굴을 인코딩하는 함수

# 1. 얼굴 찾는 함수
def find_faces(img): 

  # detector를 쓰면 찾은 얼굴이 dets에 들어감
  # dets : 탐지된 얼굴의 위치 정보가 담긴 리스트, 각 요소는 dlib.rectangle 객체로 표현됨.
  # 1 사용 이유 : 이미지 피라미드와 히스토그램을 사용하여 얼굴을 탐지하는데, 1은 업샘플링 횟수를 의미함.
  # 업샘플링을 많이 하면 작은 얼굴도 탐지할 수 있지만, 처리 속도가 느려질 수 있음. -> 따라서 1은 적절한 균형을 제공함.
  dets = detector(img, 1)

# 얼굴을 못 찾을 시, 빈 배열을 반환
  if len(dets) == 0: 
    return np.empty(0), np.empty(0), np.empty(0)

  # rects : 탐지된 얼굴의 위치 정보가 담긴 리스트, 각 요소는 ((left, top), (right, bottom)) 형태의 튜플로 표현됨.
  # shapes : 탐지된 얼굴의 랜드마크 정보가 담긴 리스트
  rects, shapes = [], [] 

  # zeros : dets의 길이만큼의 얼굴에 대해 68개의 랜드마크 좌표를 저장할 수 있는 3차원 배열을 생성, dtype=int는 정수형으로 저장하겠다는 의미
    # 3차원 배열 생성 이유 : 여러 얼굴이 탐지될 수 있기 때문에, 각 얼굴마다 68개의 랜드마크 좌표를 저장하기 위해 3차원 배열이 필요함.
    # 4차원은 필요 없음 : 얼굴마다 68개의 랜드마크 좌표가 2차원 배열로 표현되므로, 3차원 배열이면 충분함.
  shapes_np = np.zeros((len(dets), 68, 2), dtype=np.int)

  # 탐지된 얼굴마다 반복하면서, 얼굴 위치 정보와 랜드마크 정보를 추출하여 rects, shapes, shapes_np에 저장
    # rects : 얼굴 위치 정보가 담긴 리스트, shapes : 얼굴 랜드마크 정보가 담긴 리스트, shapes_np : 얼굴 랜드마크 좌표를 저장하는 3차원 배열
    # enumrate 역할 : dets 리스트에서 각 요소와 해당 요소의 인덱스를 반환하는 함수, k는 인덱스, d는 요소
  for k, d in enumerate(dets): # 얼굴마다 반복

    # rect : 탐지된 얼굴의 위치 정보가 담긴 튜플, ((left, top), (right, bottom)) 형태로 표현됨. d.left(), d.top(), d.right(), d.bottom()는 각각 얼굴의 왼쪽, 위쪽, 오른쪽, 아래쪽 좌표를 반환하는 함수
    rect = ((d.left(), d.top()), (d.right(), d.bottom()))
    rects.append(rect) # 얼굴 위치 리스트에 추가

    # sp(img, d) : 이미지에서 탐지된 얼굴의 랜드마크 정보를 추출하는 함수, img는 입력 이미지, d는 탐지된 얼굴의 위치 정보가 담긴 dlib.rectangle 객체
    # sp는 위에서 정의함
    # shape에 68개의 점이 나옴
    shape = sp(img, d)

    # 랜드마크 68개마다 반복
    for i in range(0,68): 
      # shapes_np[k][i]는 k번째 얼굴의 i번째 랜드마크 좌표를 저장하는 위치
      shapes_np[k][i] = (shape.part(i).x, shape.part(i).y)

    # 얼굴 랜드마크 리스트에 추가
    shapes.append(shape)

  # shapes와 shapes_np 둘 다 얼굴 랜드마크 정보를 담고 있지만,
    # shapes는 dlib의 shape 객체로 표현되고, shapes_np는 numpy 배열로 표현됨.
    # shapes는 dlib의 얼굴 인식 모델에서 사용되고, shapes_np는 이후에 벡터 연산을 위해 사용됨.

  # 얼굴 위치, 랜드마크 객체, 랜드마크 좌표 반환  
  return rects, shapes, shapes_np 


# 2. 얼굴을 인코딩하는 함수
  # => 이미지와 랜드마크를 인코더에 넣어주면, 128개의 벡터가 나옴 
  # -> 이 벡터의 숫자들로 사람의 얼굴을 구분.
  # -> 128개의 벡터의 거리가 얼마냐에 따라서 같은 사람인지 다른 사람인지 구분할 수 있음
    # input을 img와 shapes로 받음 (RGB, 얼굴 랜드마크 객체)
def encode_face(img, shapes): 

   # 얼굴 인코딩을 저장할 리스트
  face_descriptors = []

  # shapes : 얼굴 랜드마크 정보가 담긴 리스트
  for shape in shapes:
    # 얼굴 인코딩 계산, 여기서 img와 shape(얼굴 랜드마크 객체)를 넣음
    face_descriptor = facerec.compute_face_descriptor(img, shape)
    # 얼굴 인코딩 리스트에 추가
    face_descriptors.append(np.array(face_descriptor)) 

  # 얼굴 인코딩 배열 반환
  return np.array(face_descriptors) 



# 새 영상 입력
video_path = 'img/matrix_video_1.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
  exit()



# 출력 비디오 파일 설정 부분

# 순서대로 성공 여부, 프레임 (성공 여부는 안 씀)
  # 프레임 하나를 읽어서 원본 해상도 파악하기 위한 용도
  # img_bgr의 shape => 높이, 너비, 채널
_, img_bgr = cap.read() 

# 상하 여백
padding_size = 0
# 출력 영상 너비를 900px로 고정
resized_width = 900

video_size = (resized_width, int(img_bgr.shape[0] * resized_width // img_bgr.shape[1]))
# 위 사이즈에서 상하 여백 포함해서 출력
output_size = (resized_width, int(img_bgr.shape[0] * resized_width // img_bgr.shape[1] + padding_size * 2))

# fourcc를 이용해 코덱 지정 (mp4v = MPEG-4)
fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
# (video_path.split('.')[0]) : 확장자 제거 위함. .기준으로 분리하여 배열 만들어서 앞의 파일명 가져옴
# '%s_output.mp4' → 입력 파일명에 _output 붙인 파일명 (예: test.mp4 → test_output.mp4)
# cap.get(cv2.CAP_PROP_FPS) : 원본과 동일한 FPS 유지
writer = cv2.VideoWriter('%s_output.mp4' % (video_path.split('.')[0]), fourcc, cap.get(cv2.CAP_PROP_FPS), output_size)


# While문 시작 (프레임마다)
  # ret : 성공 여부
while True:
  ret, img_bgr = cap.read()
  if not ret:
    break

  # BGR(openCV에서 읽으면) -> RGB(dlib에 사용될)
  img_bgr = cv2.resize(img_bgr, video_size)
  img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

  # 얼굴 탐지
    # dets : 탐지된 얼굴의 위치 정보가 담긴 리스트, 각 요소는 dlib.rectangle 객체로 표현됨.
            # 즉, 감지된 얼굴 목록
    # 1 사용 이유 : 이미지 피라미드와 히스토그램을 사용하여 얼굴을 탐지하는데, 1은 업샘플링 횟수를 의미함.
    # 업샘플링을 많이 하면 작은 얼굴도 탐지할 수 있지만, 처리 속도가 느려질 수 있음. -> 따라서 1은 적절한 균형을 제공함.
  dets = detector(img_bgr, 1)


  # 탐지된 얼굴마다 반복하면서,
    #    얼굴 위치 정보와 랜드마크 정보를 추출하여 rects, shapes, shapes_np에 저장
    #    + 벡터 생성
    # rects : 얼굴 위치 정보가 담긴 리스트, shapes : 얼굴 랜드마크 정보가 담긴 리스트, shapes_np : 얼굴 랜드마크 좌표를 저장하는 3차원 배열
    # enumrate 역할 : dets 리스트에서 각 요소와 해당 요소의 인덱스를 반환하는 함수, k는 인덱스, d는 요소
  for k, d in enumerate(dets):

    # 랜드마크를 찾음
    shape = sp(img_rgb, d)
    # 128차원 벡터로 변환 (=> 지문 같은 것.)
    face_descriptor = facerec.compute_face_descriptor(img_rgb, shape)

    # 기본값 세팅 (여기서 0,0,255는 빨강)
    last_found = {'name': 'unknown', 'dist': 0.6, 'color': (0,0,255)}

    for name, saved_desc in descs.items():
      # 벡터 거리 계산
      dist = np.linalg.norm([face_descriptor] - saved_desc, axis=1)

      # 0.6보다 작다고 하면 last_found 내 값 변경 및 색깔도 255,255,255면 흰색
      if dist < last_found['dist']:
        last_found = {'name': name, 'dist': dist, 'color': (255,255,255)}

    # 얼굴 주위에 사각형 그리기
    cv2.rectangle(img_bgr, pt1=(d.left(), d.top()), pt2=(d.right(), d.bottom()), color=last_found['color'], thickness=2)
    # 이름 텍스트 표시
    cv2.putText(img_bgr, last_found['name'], org=(d.left(), d.top()), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=last_found['color'], thickness=2)

  # 결과 프레임을 비디오 파일로 저장
  writer.write(img_bgr)

  # 화면에 실시간 표시
  cv2.imshow('img', img_bgr)
  if cv2.waitKey(1) == ord('q'):
    break

# 리소스 해제
cap.release()
writer.release()
