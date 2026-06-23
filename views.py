from django.shortcuts import render

import os
from keras.preprocessing import image
from keras.preprocessing.image import ImageDataGenerator
from keras.models import Sequential
from keras.layers import Convolution2D
from keras.layers import MaxPooling2D
from keras.layers import Flatten
from keras.layers import Dense
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import tkinter
import numpy as np
import cv2
import imutils
import pyttsx3
from gtts import gTTS
import pygame
import time


# Create your views here.
def index(request):
    return render(request, 'AdminApp/index.html')


def login(request):
    return render(request, 'AdminApp/index.html')


def LogAction(request):
    username = request.POST.get('username')
    password = request.POST.get('password')
    if username == 'Admin' and password == 'Admin':
        return render(request, 'AdminApp/AdminHome.html')
    else:
        context = {'data': 'Login Failed ....!!'}
        return render(request, 'AdminApp/index.html', context)


def home(request):
    return render(request, 'AdminApp/AdminHome.html')


global dataset


def loaddataset(request):
    global dataset
    dataset = "dataset"
    context = {'data': 'Traffic Sign Dataset Uploaded Successfully..!!'}
    return render(request, 'AdminApp/AdminHome.html', context)


global training_set, test_set


def ImageGenerate(request):
    global training_set, test_set
    train_datagen = ImageDataGenerator(shear_range=0.1, zoom_range=0.1, horizontal_flip=True)
    test_datagen = ImageDataGenerator()
    training_set = train_datagen.flow_from_directory(dataset,
                                                     target_size=(48, 48),
                                                     batch_size=32,
                                                     save_format='ppm',
                                                     class_mode='categorical',
                                                     shuffle=True)
    test_set = test_datagen.flow_from_directory(dataset,
                                                target_size=(48, 48),
                                                batch_size=32,
                                                save_format='ppm',
                                                class_mode='categorical',
                                                shuffle=False)

    context = {'data': "Generated Training And Testing Images successfully"}
    return render(request, 'AdminApp/AdminHome.html', context)


global classifier


def generateCNN(request):
    global classifier
    if os.path.exists("model\\model_weights.h5"):
        classifier = Sequential()
        classifier.add(Convolution2D(32, kernel_size=(3, 3), input_shape=(48, 48, 3), activation='relu'))
        classifier.add(MaxPooling2D(pool_size=(2, 2)))
        classifier.add(Convolution2D(32, kernel_size=(3, 3), activation='relu'))
        classifier.add(MaxPooling2D(pool_size=(2, 2)))
        classifier.add(Flatten())
        classifier.add(Dense(activation="relu", units=128))
        classifier.add(Dense(activation="softmax", units=43))
        classifier.load_weights('model/model_weights.h5')
        context = {"data": "CNN Model Generated Successfully.."}
        return render(request, 'AdminApp/AdminHome.html', context)
    else:
        classifier = Sequential()
        classifier.add(Convolution2D(32, kernel_size=(3, 3), input_shape=(48, 48, 3), activation='relu'))
        classifier.add(MaxPooling2D(pool_size=(2, 2)))
        classifier.add(Convolution2D(32, kernel_size=(3, 3), activation='relu'))
        classifier.add(MaxPooling2D(pool_size=(2, 2)))
        classifier.add(Flatten())
        classifier.add(Dense(activation="relu", units=128))
        classifier.add(Dense(activation="softmax", units=43))
        classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model = classifier.fit_generator(training_set,
                                 steps_per_epoch=150,
                                 epochs=50,
                                 validation_data=test_set,
                                 validation_steps=80)
        classifier.save_weights('model/model_weights.h5')
        final_val_accuracy = model.history['accuracy'][-1]
        msg=f'Final Accuracy: {final_val_accuracy:.4f}'
        context = {"data": "CNN Model Generated Successfully..", "msg":msg}
        return render(request, 'AdminApp/AdminHome.html', context)



def uploadSingImage(request):
    return render(request, 'AdminApp/Upload.html')


global filename, uploaded_file_url


def fileUpload(request):
    global filename, uploaded_file_url
    if request.method == 'POST' and request.FILES['myfile']:
        myfile = request.FILES['myfile']
        fs = FileSystemStorage()
        location = myfile.name
        filename = fs.save(myfile.name, myfile)
        uploaded_file_url = fs.url(filename)
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        imagedisplay = cv2.imread(BASE_DIR + "/" + uploaded_file_url)
        oringinal = imagedisplay.copy()
        dis_img = imutils.resize(oringinal, width=400)
        cv2.imshow('uploaded Image', dis_img)
        cv2.waitKey(0)
    context = {'data': 'Traffic Sign Uploaded Successfully'}
    return render(request, 'AdminApp/Upload.html', context)




def RecognizeSign(request):

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    imagetest = image.load_img(BASE_DIR + "/" + uploaded_file_url, target_size=(48, 48))
    imagetest = image.img_to_array(imagetest)
    imagetest = np.expand_dims(imagetest, axis=0)
    loaded_classifier = Sequential()
    loaded_classifier.add(Convolution2D(32, kernel_size=(3, 3), input_shape=(48, 48, 3), activation='relu'))
    loaded_classifier.add(MaxPooling2D(pool_size=(2, 2)))
    loaded_classifier.add(Convolution2D(32, kernel_size=(3, 3), activation='relu'))
    loaded_classifier.add(MaxPooling2D(pool_size=(2, 2)))
    loaded_classifier.add(Flatten())
    loaded_classifier.add(Dense(activation="relu", units=128))
    loaded_classifier.add(Dense(activation="softmax", units=43))
    loaded_classifier.load_weights('model/model_weights.h5')
    pred = loaded_classifier.predict(imagetest)

    predict = np.argmax(pred)
    # English
    classes_en = {
        0:'Speed limit (20km/h)',
        1:'Speed limit (30km/h)',
        2:'Speed limit (50km/h)',
        3:'Speed limit (60km/h)',
        4:'Speed limit (70km/h)',
        5:'Speed limit (80km/h)',
        6:'End of speed limit (80km/h)',
        7:'Speed limit (100km/h)',
        8:'Speed limit (120km/h)',
        9:'No passing',
        10:'No passing vehicles over 3.5 tons',
        11:'Right-of-way at intersection',
        12:'Priority road',
        13:'Yield',
        14:'Stop',
        15:'No vehicles',
        16:'Vehicles over 3.5 tons prohibited',
        17:'No entry',
        18:'General caution',
        19:'Dangerous curve left',
        20:'Dangerous curve right',
        21:'Double curve',
        22:'Bumpy road',
        23:'Slippery road',
        24:'Road narrows on the right',
        25:'Road work',
        26:'Traffic signals',
        27:'Pedestrians',
        28:'Children crossing',
        29:'Bicycles crossing',
        30:'Beware of ice/snow',
        31:'Wild animals crossing',
        32:'End speed + passing limits',
        33:'Turn right ahead',
        34:'Turn left ahead',
        35:'Ahead only',
        36:'Go straight or right',
        37:'Go straight or left',
        38:'Keep right',
        39:'Keep left',
        40:'Roundabout mandatory',
        41:'End of no passing',
        42:'End no passing vehicles more than 3.5 tons'
    }


    # Hindi
    classes_hi = {
        0:'गति सीमा 20 किमी/घंटा',
        1:'गति सीमा 30 किमी/घंटा',
        2:'गति सीमा 50 किमी/घंटा',
        3:'गति सीमा 60 किमी/घंटा',
        4:'गति सीमा 70 किमी/घंटा',
        5:'गति सीमा 80 किमी/घंटा',
        6:'80 किमी/घंटा गति सीमा समाप्त',
        7:'गति सीमा 100 किमी/घंटा',
        8:'गति सीमा 120 किमी/घंटा',
        9:'ओवरटेक करना मना है',
        10:'3.5 टन से अधिक वाहन ओवरटेक नहीं कर सकते',
        11:'चौराहे पर प्राथमिकता',
        12:'प्राथमिक सड़क',
        13:'रास्ता दीजिए',
        14:'रुकिए',
        15:'वाहनों का प्रवेश वर्जित',
        16:'3.5 टन से अधिक वाहन प्रतिबंधित',
        17:'प्रवेश निषेध',
        18:'सामान्य सावधानी',
        19:'खतरनाक मोड़ बाईं ओर',
        20:'खतरनाक मोड़ दाईं ओर',
        21:'दोहरा मोड़',
        22:'ऊबड़-खाबड़ सड़क',
        23:'फिसलन भरी सड़क',
        24:'दाईं ओर सड़क संकरी',
        25:'सड़क निर्माण कार्य',
        26:'ट्रैफिक सिग्नल',
        27:'पैदल यात्री',
        28:'बच्चों का मार्ग',
        29:'साइकिल पार मार्ग',
        30:'बर्फ या हिम से सावधान',
        31:'जंगली जानवर पार मार्ग',
        32:'गति और ओवरटेक सीमा समाप्त',
        33:'आगे दाईं ओर मुड़ें',
        34:'आगे बाईं ओर मुड़ें',
        35:'सीधे आगे जाएँ',
        36:'सीधे जाएँ या दाईं ओर मुड़ें',
        37:'सीधे जाएँ या बाईं ओर मुड़ें',
        38:'दाईं ओर रहें',
        39:'बाईं ओर रहें',
        40:'राउंडअबाउट अनिवार्य',
        41:'ओवरटेक समाप्त',
        42:'3.5 टन से अधिक वाहन ओवरटेक समाप्त'
    }


    # Telugu
    classes_te = {
        0:'వేగ పరిమితి 20 కి.మీ/గంట',
        1:'వేగ పరిమితి 30 కి.మీ/గంట',
        2:'వేగ పరిమితి 50 కి.మీ/గంట',
        3:'వేగ పరిమితి 60 కి.మీ/గంట',
        4:'వేగ పరిమితి 70 కి.మీ/గంట',
        5:'వేగ పరిమితి 80 కి.మీ/గంట',
        6:'80 కి.మీ/గంట వేగ పరిమితి ముగింపు',
        7:'వేగ పరిమితి 100 కి.మీ/గంట',
        8:'వేగ పరిమితి 120 కి.మీ/గంట',
        9:'ఓవర్‌టేక్ చేయరాదు',
        10:'3.5 టన్నుల కంటే ఎక్కువ వాహనాలకు ఓవర్‌టేక్ నిషేధం',
        11:'జంక్షన్ వద్ద ప్రాధాన్యత',
        12:'ప్రాధాన్య రహదారి',
        13:'దారి ఇవ్వండి',
        14:'ఆగండి',
        15:'వాహనాలకు ప్రవేశం లేదు',
        16:'3.5 టన్నుల కంటే ఎక్కువ వాహనాలు నిషేధం',
        17:'ప్రవేశం లేదు',
        18:'సాధారణ హెచ్చరిక',
        19:'ఎడమవైపు ప్రమాదకర మలుపు',
        20:'కుడివైపు ప్రమాదకర మలుపు',
        21:'డబుల్ మలుపు',
        22:'గుంతల రహదారి',
        23:'జారుడు రహదారి',
        24:'కుడివైపు రహదారి ఇరుకు',
        25:'రోడ్డు పనులు జరుగుతున్నాయి',
        26:'ట్రాఫిక్ సిగ్నల్స్',
        27:'పాదచారులు',
        28:'పిల్లలు దాటే ప్రదేశం',
        29:'సైకిళ్లు దాటే ప్రదేశం',
        30:'మంచు లేదా హిమం జాగ్రత్త',
        31:'అడవి జంతువులు దాటే ప్రదేశం',
        32:'వేగ మరియు ఓవర్‌టేక్ పరిమితి ముగింపు',
        33:'ముందు కుడివైపు తిరగండి',
        34:'ముందు ఎడమవైపు తిరగండి',
        35:'నేరుగా వెళ్లండి',
        36:'నేరుగా లేదా కుడివైపు వెళ్లండి',
        37:'నేరుగా లేదా ఎడమవైపు వెళ్లండి',
        38:'కుడివైపు ఉండండి',
        39:'ఎడమవైపు ఉండండి',
        40:'రౌండబౌట్ తప్పనిసరి',
        41:'ఓవర్‌టేక్ ముగింపు',
        42:'3.5 టన్నుల కంటే ఎక్కువ వాహనాల ఓవర్‌టేక్ ముగింపు'
    }

    # Get messages in 3 languages
    msg_en = classes_en[predict]
    msg_te = classes_te[predict]
    msg_hi = classes_hi[predict]

    data = "Traffic Sign Recognized As : " + msg_en

    # Display image
    imagedisplay = cv2.imread(BASE_DIR + "/" + uploaded_file_url)

    oring = imagedisplay.copy()

    output = imutils.resize(oring, width=400)

    # Show English text on image
    cv2.putText(output,
                msg_en,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (1, 204, 0),
                2)

    cv2.imshow("Traffic Sign", output)

    # Initialize pygame
    pygame.mixer.init()

    # ---------------- ENGLISH ----------------
    tts_en = gTTS(text=msg_en, lang='en')
    tts_en.save("english.mp3")

    pygame.mixer.music.load("english.mp3")
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        continue

    time.sleep(1)

    # ---------------- TELUGU ----------------
    tts_te = gTTS(text=msg_te, lang='te')
    tts_te.save("telugu.mp3")

    pygame.mixer.music.load("telugu.mp3")
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        continue

    time.sleep(1)

    # ---------------- HINDI ----------------
    tts_hi = gTTS(text=msg_hi, lang='hi')
    tts_hi.save("hindi.mp3")

    pygame.mixer.music.load("hindi.mp3")
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        continue

    cv2.waitKey(0)

    context = {'data': data}
    return render(request,'AdminApp/AdminHome.html', context)
