import cv2, dlib 
import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as path_effects

descs = np.load('img/descs.npy', allow_pickle=True).item() 

# 얼굴 탐지 모델
detector = dlib.get_frontal_face_detector() 
# 얼굴 랜드마크 탐지 모델
sp = dlib.shape_predictor('models/shape_predictor_68_face_landmarks.dat') 
# 얼굴 인식 모델 (벡터)
facerec = dlib.face_recognition_model_v1('models/dlib_face_recognition_resnet_model_v1.dat')


# 1. 얼굴 탐지 및 랜드마크 예측 함수
def find_faces(img): 

  # dets : 탐지된 얼굴의 위치 정보가 담긴 리스트
  dets = detector(img, 1)

  if len(dets) == 0: 
    return np.empty(0), np.empty(0), np.empty(0)

  # rects : 탐지된 얼굴의 위치 정보가 담긴 리스트. ((left, top), (right, bottom)) 형태로 표현됨
  # shapes : 탐지된 얼굴의 랜드마크 정보가 담긴 리스트
  # zeros : dets의 길이만큼의 얼굴에 대해 68개의 랜드마크 좌표를 저장할 수 있는 3차원 배열
  rects, shapes = [], [] 
  shapes_np = np.zeros((len(dets), 68, 2), dtype=np.int)

  for k, d in enumerate(dets):

    rect = ((d.left(), d.top()), (d.right(), d.bottom()))
    rects.append(rect) # 얼굴 위치 리스트에 추가

    # sp(img, d) : 이미지에서 탐지된 얼굴의 랜드마크 정보를 추출하는 함수, img는 입력 이미지, d는 탐지된 얼굴의 위치 정보가 담긴 dlib.rectangle 객체
    shape = sp(img, d)

    # 랜드마크 68개마다 반복
    for i in range(0,68): 
      shapes_np[k][i] = (shape.part(i).x, shape.part(i).y)

    shapes.append(shape)

  return rects, shapes, shapes_np 


# 2. 얼굴을 인코딩하는 함수 (얼굴 인식 모델을 사용하여 얼굴 특징 벡터 생성하는 함수)
def encode_face(img, shapes): 
  face_descriptors = []

  for shape in shapes:
    face_descriptor = facerec.compute_face_descriptor(img, shape)
    face_descriptors.append(np.array(face_descriptor)) 

  return np.array(face_descriptors) 



# 새 영상 입력
video_path = 'img/matrix_video_1.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
  exit()



# 출력 비디오 파일 설정 부분

# 해상도 파악
  # 성공 여부, 프레임 (성공 여부는 안 씀)
  # img_bgr의 shape => 높이, 너비, 채널
_, img_bgr = cap.read() 

padding_size = 0 #(수정해서 확인)
resized_width = 900

video_size = (resized_width, int(img_bgr.shape[0] * resized_width // img_bgr.shape[1]))
output_size = (resized_width, int(img_bgr.shape[0] * resized_width // img_bgr.shape[1] + padding_size * 2))

# fourcc를 이용해 코덱 지정 (mp4v = MPEG-4)
fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
# cap.get(cv2.CAP_PROP_FPS) : 원본과 동일한 FPS 유지
writer = cv2.VideoWriter('%s_output.mp4' % (video_path.split('.')[0]), fourcc, cap.get(cv2.CAP_PROP_FPS), output_size)



while True:
  ret, img_bgr = cap.read()
  if not ret:
    break

  # BGR(openCV에서 읽으면) -> RGB(dlib에 사용될)
  img_bgr = cv2.resize(img_bgr, video_size)
  img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

  # 얼굴 탐지.
  dets = detector(img_bgr, 1)


  # 탐지된 얼굴마다 반복하면서,sp(얼굴 위치 정보 & 랜드마크 정보 추출) + facerec
  for k, d in enumerate(dets):

    shape = sp(img_rgb, d)
    face_descriptor = facerec.compute_face_descriptor(img_rgb, shape)

    # 기본값 세팅 (여기서 0,0,255는 빨강)
    last_found = {'name': 'unknown', 'dist': 0.6, 'color': (0,0,255)}

    for name, saved_desc in descs.items():
      dist = np.linalg.norm([face_descriptor] - saved_desc, axis=1)

      # 색깔 255,255,255면 흰색
      if dist < last_found['dist']:
        last_found = {'name': name, 'dist': dist, 'color': (255,255,255)}

    cv2.rectangle(img_bgr, pt1=(d.left(), d.top()), pt2=(d.right(), d.bottom()), color=last_found['color'], thickness=2)
    cv2.putText(img_bgr, last_found['name'], org=(d.left(), d.top()), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=last_found['color'], thickness=2)

  # 결과 프레임을 비디오 파일로 저장
  writer.write(img_bgr)

  cv2.imshow('img', img_bgr)
  if cv2.waitKey(1) == ord('q'):
    break

# 리소스 해제
cap.release()
writer.release()
