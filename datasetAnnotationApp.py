#dovrsi!!
#https://www.open3d.org/html/tutorial/Advanced/interactive_visualization.html

# python -m PyInstaller --onefile --windowed datasetAnnotationApp.py

import sys
from PyQt5 import QtWidgets
from PyQt5.QtGui import QCloseEvent, QFont, QPixmap
from PyQt5.QtGui import QWindow
import open3d as o3d
import cv2
import numpy as np
import copy
import json
import os
import vtk
import csv
import os.path
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QOpenGLWidget, QGridLayout
import win32gui
from subprocess import Popen, PIPE


#Asus camera
FX_RGB = 570.3422241210938
FY_RGB = 570.3422241210938
CX_RGB = 319.5
CY_RGB = 239.5

FX_DEPTH = 570.3422241210938
FY_DEPTH = 570.3422241210938
CX_DEPTH = 314.5
CY_DEPTH = 235.5
camera_depth=o3d.camera.PinholeCameraIntrinsic(640,480,FX_DEPTH,FX_DEPTH,CX_DEPTH,CY_DEPTH)

fileName = 'treesAndPointsForPruning.csv'

#metoda koja omogućava klikanje po PCB slici i ispisuje kordinate, "shift + left click" za pojavljivanje točke
# Q za gašenje i anotiranje sljedeće slike
vis =  o3d.visualization.VisualizerWithEditing()
Closing_flag = False
def pick_points(pcd):
        global vis 
        vis = o3d.visualization.VisualizerWithEditing()
        vis.create_window(window_name = "Open3D Oblak točaka", width=640, height=480,left=820, top=390)
        vis.add_geometry(pcd)
        vis.run()  # user picks points
        vis.destroy_window()
        print("")
        return vis.get_picked_points()




def saveImageNameAndPickedPoints(imageName_imageNumber_listOfCoordinates):

    fields = ['imageName', 'imageNumber', 'listOfCoordinates']
    if(os.path.exists(fileName)):
        with open(fileName, 'a',newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(imageName_imageNumber_listOfCoordinates)
    else:
        with open(fileName, 'a',newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(fields)
            csvwriter.writerow(imageName_imageNumber_listOfCoordinates)


#provjerava postoji li file, ako ga nema, onda brojanje kreće od prve slike
# ako ima file-a čita zadnji redak i provjerava broj anotacije
def checkLastAnotatedImage():
    starting_number = 0
    if(os.path.exists(fileName)):#current_directory + fileName)):
         with open(fileName, 'r') as csvfile:
           finalInput = csvfile.readlines()[-1]
           starting_number = int(finalInput.split(",")[0][4:]) +1 #finalInput.split(",")[0].split("_")[1]) +1  #int(finalInput.split(",")[0][4:]) +1

           print(starting_number)
    return starting_number


def rotX(theta):
    Rx = [[1, 0 , 0,0], [0 , np.cos(theta), -np.sin(theta),0], [0, np.sin(theta), np.cos(theta),0],[0, 0, 0, 1]]
    return Rx

def rotY(theta):
    Ry = [[np.cos(theta), 0 , np.sin(theta),0], [0 , 1, 0,0], [ -np.sin(theta),0, np.cos(theta),0],[0, 0, 0, 1]]
    return Ry

def rotZ(theta):
    Rz = [[np.cos(theta),-np.sin(theta) , 0,0], [np.sin(theta) , np.cos(theta), 0,0], [0, 0, 1,0], [0, 0, 0, 1]]
    return Rz


class my_window(QtWidgets.QMainWindow):
    def __init__(self):
        super(my_window,self).__init__()
        self.setGeometry(100,100, 1380, 800) #x,y koordinata polozaja, visina/duzina
        self.setWindowTitle("Aplikacija za anotiranje grana za rezidbu")
        self.initUI()


    def initUI(self):
        welcome_label = QtWidgets.QLabel(self) #postavljanje labele za tekst
        welcome_label.setText('Dobrodošli u aplikaciju za anotiranje slika grana.')
        font = QFont()
        font.setPointSize(18)
        welcome_label.setFont(font)
        welcome_label.adjustSize()
        welcome_label.move(70,30)


        info_label = QtWidgets.QLabel(self) #postavljanje labele za tekst
        info_label.setText('Pravila za anotiranje: \n\
        1.) pritisnuti gumb "Započni anotaciju" za početaka anotiranja, \n\
        2.) Za odabiranje točke gdje se treba orezati grana pritisnuti "CTRL + lijevi klik miša", \n\
        3.) Za brisanje točke kliknuti "CTLR + lijevi klik miša" na točku za brisanje, \n\
        4.) Kada je slika anotirana stisnuti Q (automatsko spremanje), \n\
        5.) Za nastavak anotiranja pritisnuti gumb "Sljedeća slika" u aplikaciji,\n\
        6.) Za završetak anotiranja pritisnuti "X" u aplikaciji.')
        font = QFont()
        font.setPointSize(12)
        info_label.setFont(font)
        info_label.adjustSize()
        info_label.move(70,60)

        font2 = QFont()
        font2.setPointSize(25)
        thank_you_label = QtWidgets.QLabel(self)
        thank_you_label.setFont(font2)
        thank_you_label.move(220,220)
    

        image = QtWidgets.QLabel(self)
        working_label = QtWidgets.QLabel(self)
     
        def anotacija(self):
                    global Closing_flag
                    btn_anotate.setEnabled(False)
                    thank_you_label.hide()
                    image.setEnabled(True)

                    #Text of which image is currently being annotated
                    working_label.setFont(font)
                    working_label.move(220,220)

                    #Anotation
                    starting_number = checkLastAnotatedImage()
                    working_label.setText("Trenutno je učitana slika broj " + str(starting_number)+ ".")
                    working_label.adjustSize()
                    working_label.show()
                    #for i in range(starting_number,13): #50
                    i = starting_number
                    if(i<10):
                        tree="tree000" + str(i)
                        imageNumber = 0
                    else:
                        tree="tree00" + str(i)
                        imageNumber = 1
                    print("Working on tree: ", i)

                    #open3d
                   
                    color_bp = o3d.io.read_image(".\\3bot_dataset\\Before_pruning\\" + tree + "\\angle0\\color\\" + str(imageNumber) + ".png")#current_directory_color)
                    depth_bp = o3d.io.read_image(".\\3bot_dataset\\Before_pruning\\" + tree + "\\angle0\\depth\\" + str(imageNumber) + ".png")
                    print(color_bp)
                    print(depth_bp)
                    #o3d.visualization.draw_geometries([color_bp], window_name = "RGB -origigi: "+ str(tree))
                    #o3d.visualization.draw_geometries([depth_bp], window_name = "dubinska -origigi: "+ str(tree))
                    
                    rgbd_bp = o3d.geometry.RGBDImage.create_from_color_and_depth(color_bp, depth_bp, convert_rgb_to_intensity=False)
                    pcd_bp = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_bp, camera_depth)
                    #pcd_bp.transform([[0, 1, 0, 0], [-1, 0, 0, 0], [0,0 , 1, 0], [0, 0, 0, 1]]) #Rz -90
                    #pcd_bp.transform([[1, 0, 0, 0], [0, 1, 0, 0], [0,0 , -1, 0], [0, 0, 0, 1]]) #RY 180
                    pcd_bp.transform(rotZ(-np.pi))
                    pcd_bp.transform(rotY(np.pi))


                    #visualization
                    #o3d.visualization.draw_geometries([rgbd_bp], window_name = "RGB-D: "+ str(tree))
                    image.setVisible(True)
                    image.setPixmap(QPixmap(".\\3bot_dataset\\Before_pruning\\" + tree + "\\angle0\\color\\" + str(imageNumber) + ".png"))
                    image.move(70,270)
                    image.setFixedSize(640,480)

                    #chosen_points = pick_points(pcd_bp)
                    #u slučaju da se slučajno izađe na Q i ne anotira se slika, otvara ju beskonačno dok se ne anotira
                    chosen_points = False
                    while(not chosen_points and not Closing_flag):
                        chosen_points = pick_points(pcd_bp)

                    if(chosen_points):
                        print("Picked points are: ", chosen_points)
                        array_of_coordinates = np.asarray(pcd_bp.points)[chosen_points]
                        list_of_coordinates = array_of_coordinates.tolist()
                        print("Coordinates of points are: ", list_of_coordinates)

                        saveImageNameAndPickedPoints([tree ,imageNumber, list_of_coordinates])
                        btn_anotate.setEnabled(True)
                        btn_anotate.setText("Sljedeća slika")
                        image.setVisible(False)
                        thank_you_label.setText("Hvala na anotaciji slike broj "+ str(starting_number)+ "!")
                        thank_you_label.adjustSize()
                        thank_you_label.show()
                        working_label.hide()


        btn_anotate = QtWidgets.QPushButton(self)
        btn_anotate.setFont(font)
        btn_anotate.setText("Započni anotaciju")
        btn_anotate.adjustSize()
        btn_anotate.clicked.connect(anotacija)
        btn_anotate.move(50,220)



    def closeEvent(self, a0: QCloseEvent | None) -> None:
        global vis, Closing_flag
        Closing_flag = True
        vis.destroy_window()
        return super().closeEvent(a0)


 
def window():
    app = QtWidgets.QApplication(sys.argv)
    win = my_window() #destop window
    win.show()
    sys.exit(app.exec_()) #zatvori app na X
    

window()




   



