from django.urls import path
from . import views

urlpatterns = [
    path('', views.knn_index, name='knn_index'),
]
