from django.urls import path
from . import views

urlpatterns = [
    path('', views.bayes_index, name='bayes_index'),
]
