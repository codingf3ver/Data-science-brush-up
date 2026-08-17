from rest_framework import viewsets, status
from rest_framework.decorators import action, api_view, permission_classes
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticated, AllowAny
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from .models import UserProfile, FaceImage, VerificationLog
from .serializers import (
    UserProfileSerializer, FaceImageSerializer, VerificationLogSerializer,
    UserRegistrationSerializer, FaceEnrollmentSerializer, FaceVerificationSerializer
)
from .services import AWSRekognitionService, validate_image
import logging

logger = logging.getLogger(__name__)

def index(request):
    return render(request, 'index.html')

def live_capture(request):
    return render(request, 'live_capture.html')

def hybrid_interface(request):
    return render(request, 'hybrid_interface.html')

@method_decorator(csrf_exempt, name='dispatch')
class UserProfileViewSet(viewsets.ModelViewSet):
    queryset = UserProfile.objects.all()
    serializer_class = UserProfileSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return UserProfile.objects.filter(user=self.request.user)

    @action(detail=False, methods=['post'], serializer_class=FaceEnrollmentSerializer)
    def enroll_face(self, request):
        serializer = FaceEnrollmentSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        images = serializer.validated_data['images']
        user_profile = request.user.profile
        aws_service = AWSRekognitionService()

        aws_service.create_collection()

        enrolled_images = []
        errors = []

        for idx, image in enumerate(images):
            validation = validate_image(image)
            if not validation['valid']:
                errors.append(f"Image {idx + 1}: {validation['message']}")
                continue

            image.seek(0)
            image_bytes = image.read()

            face_detection = aws_service.detect_faces(image_bytes)
            if not face_detection['success']:
                errors.append(f"Image {idx + 1}: {face_detection['message']}")
                continue

            image.seek(0)
            s3_key = aws_service.upload_to_s3(image, request.user.id)
            if not s3_key:
                errors.append(f"Image {idx + 1}: Failed to upload to S3")
                continue

            external_image_id = f"{request.user.id}_{idx}"
            index_result = aws_service.index_face(s3_key, external_image_id)

            if index_result['success']:
                face_image = FaceImage.objects.create(
                    user_profile=user_profile,
                    image=image,
                    s3_key=s3_key,
                    is_primary=(idx == 0)
                )

                if idx == 0:
                    user_profile.face_id = index_result['face_id']
                    user_profile.is_face_registered = True
                    user_profile.save()

                enrolled_images.append({
                    'id': face_image.id,
                    'face_id': index_result['face_id']
                })
            else:
                errors.append(f"Image {idx + 1}: {index_result['message']}")

        if not enrolled_images:
            return Response({
                'success': False,
                'message': 'No images could be enrolled',
                'errors': errors
            }, status=status.HTTP_400_BAD_REQUEST)

        return Response({
            'success': True,
            'message': f'{len(enrolled_images)} face(s) enrolled successfully',
            'enrolled_images': enrolled_images,
            'errors': errors if errors else None
        }, status=status.HTTP_201_CREATED)

    @action(detail=False, methods=['post'], serializer_class=FaceVerificationSerializer)
    def verify_face(self, request):
        serializer = FaceVerificationSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        selfie = serializer.validated_data['selfie']
        user_profile = request.user.profile

        if not user_profile.is_face_registered:
            return Response({
                'success': False,
                'message': 'No face enrolled for this user'
            }, status=status.HTTP_400_BAD_REQUEST)

        validation = validate_image(selfie)
        if not validation['valid']:
            return Response({
                'success': False,
                'message': validation['message']
            }, status=status.HTTP_400_BAD_REQUEST)

        selfie.seek(0)
        image_bytes = selfie.read()

        aws_service = AWSRekognitionService()

        face_detection = aws_service.detect_faces(image_bytes)
        if not face_detection['success']:
            VerificationLog.objects.create(
                user_profile=user_profile,
                status='error',
                error_message=face_detection['message']
            )
            return Response({
                'success': False,
                'message': face_detection['message']
            }, status=status.HTTP_400_BAD_REQUEST)

        search_result = aws_service.search_face_by_image(image_bytes, threshold=80)

        if not search_result['success']:
            VerificationLog.objects.create(
                user_profile=user_profile,
                status='error',
                error_message=search_result['message']
            )
            return Response({
                'success': False,
                'message': search_result['message']
            }, status=status.HTTP_400_BAD_REQUEST)

        if search_result['matched']:
            matched_user_id = search_result['external_image_id'].split('_')[0]

            if str(request.user.id) == matched_user_id:
                VerificationLog.objects.create(
                    user_profile=user_profile,
                    status='success',
                    confidence=search_result['confidence'],
                    similarity=search_result['similarity']
                )
                return Response({
                    'success': True,
                    'verified': True,
                    'message': 'Face verified successfully',
                    'similarity': search_result['similarity'],
                    'confidence': search_result['confidence']
                }, status=status.HTTP_200_OK)
            else:
                VerificationLog.objects.create(
                    user_profile=user_profile,
                    status='failed',
                    error_message='Face matched but to different user'
                )
                return Response({
                    'success': False,
                    'verified': False,
                    'message': 'Face verification failed'
                }, status=status.HTTP_401_UNAUTHORIZED)
        else:
            VerificationLog.objects.create(
                user_profile=user_profile,
                status='failed',
                error_message='No matching face found'
            )
            return Response({
                'success': False,
                'verified': False,
                'message': 'Face verification failed - no match found'
            }, status=status.HTTP_401_UNAUTHORIZED)

    @action(detail=False, methods=['get'])
    def verification_history(self, request):
        user_profile = request.user.profile
        logs = VerificationLog.objects.filter(user_profile=user_profile)[:20]
        serializer = VerificationLogSerializer(logs, many=True)
        return Response(serializer.data)

@api_view(['POST'])
@permission_classes([AllowAny])
def register_user(request):
    serializer = UserRegistrationSerializer(data=request.data)
    if serializer.is_valid():
        user = serializer.save()
        return Response({
            'success': True,
            'message': 'User registered successfully',
            'user_id': user.id,
            'username': user.username
        }, status=status.HTTP_201_CREATED)
    return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

@api_view(['POST'])
@permission_classes([AllowAny])
def login_user(request):
    username = request.data.get('username')
    password = request.data.get('password')

    if not username or not password:
        return Response({
            'success': False,
            'message': 'Username and password are required'
        }, status=status.HTTP_400_BAD_REQUEST)

    user = authenticate(username=username, password=password)

    if user:
        login(request, user)
        return Response({
            'success': True,
            'message': 'Login successful',
            'user': {
                'id': user.id,
                'username': user.username,
                'email': user.email
            }
        }, status=status.HTTP_200_OK)
    else:
        return Response({
            'success': False,
            'message': 'Invalid credentials'
        }, status=status.HTTP_401_UNAUTHORIZED)
