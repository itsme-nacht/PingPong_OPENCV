import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import random



#Paddle
class Paddle:
    def __init__(self):
        self.Height = 15

    def move_paddle(self, frame, HandX, HandY):
        self.leftPaddleX = HandX - 10
        self.leftPaddleY = HandY
        self.left_endX = HandX + 20
        self.EndY = HandY - self.Height
        
        self.CenterPaddleX = self.left_endX
        self.Center_endX = self.CenterPaddleX + 30
        self.CenterPaddleY = HandY

        self.RightPadlleX = self.Center_endX
        self.RightPaddleY = HandY
        self.Right_endX = self.RightPadlleX + 30

        print(self.leftPaddleX)


        cv.rectangle(frame, (self.leftPaddleX, HandY), (self.left_endX, HandY - self.Height), (0, 255, 0), -1)
        cv.rectangle(frame, (self.CenterPaddleX, HandY), (self.Center_endX, HandY - self.Height), (255, 255, 255), -1)
        cv.rectangle(frame, (self.RightPadlleX, self.RightPaddleY), (self.Right_endX, HandY  - self.Height), (0, 255, 0), -1) 



        


class ball:
    def __init__(self):
        self.color = (255, 0, 0)
        self.radius = 10
        self.ball_x = 300
        self.ball_y = 300
        self.velocityX = 0
        self.velocityY = 5
        
        


    def check_collsion(self, paddleX, paddleY, End_paddleX, End_paddleY):
            if self.Advance_end_hitbox_Y >= paddleY and self.HitboxEnd_x <= End_paddleX and self.HitboxEnd_x >= paddleX and self.Advance_Hitbox_Y <= End_paddleY:
                self.velocityX = 10
                self.velocityY = -self.velocityY
                self.velocityX = -self.velocityX

    def central_collision(self, paddleX, paddleY, End_paddleX, End_paddleY):
        if self.Advance_end_hitbox_Y >= paddleY and self.HitboxEnd_x <= End_paddleX and self.HitboxEnd_x >= paddleX and self.Advance_Hitbox_Y <= End_paddleY:
                self.velocityX = 0
                self.velocityY = -self.velocityY
               
    def right_collision(self, paddleX, paddleY, End_paddleX, End_paddleY):
        if self.Advance_end_hitbox_Y >= paddleY and self.HitboxEnd_x <= End_paddleX and self.HitboxEnd_x >= paddleX and self.Advance_Hitbox_Y <= End_paddleY:
                self.velocityX = 10
                self.velocityY = -self.velocityY
                

                



    def move(self,frame,frame_width, frame_height):
        #border Bounce
        

        if self.ball_y >=  frame_height  - self.radius:
            self.velocityY = -self.velocityY

        if self.ball_y < self.radius :
            self.velocityY = -self.velocityY

        if self.ball_x < self.radius:
            self.velocityX = -self.velocityX
            
        
        if self.ball_x > frame_width - self.radius:
            self.velocityX = -self.velocityX

        
        #print(self.ball_y)
        self.ball_x += self.velocityX
        self.ball_y += self.velocityY

        self.HitboxX = self.ball_x - self.radius 
        self.HitboxY = self.ball_y - self.radius

        self.HitboxWidth = self.radius * 2
        self.HitboxHeight = self.radius * 2

        self.HitboxEnd_x = self.HitboxX + self.HitboxWidth
        self.HitboxEnd_y = self.HitboxY + self.HitboxHeight

        self.Advance_Hitbox_X = self.HitboxX + self.velocityX 
        self.Advance_Hitbox_Y = self.HitboxY + self.velocityY 

        self.Advance_end_Hitbox_X = self.HitboxEnd_x + self.velocityX 
        self.Advance_end_hitbox_Y = self.HitboxEnd_y + self.velocityY 

        

    
        
        

        
        

        cv.circle(frame,(self.ball_x, self.ball_y), self.radius, self.color, -1)
        #cv.rectangle(frame, (self.HitboxX, self.HitboxY),(self.HitboxEnd_x, self.HitboxEnd_y), (255, 255, 255), -1)
        #cv.rectangle(frame,(self.Advance_Hitbox_X, self.Advance_Hitbox_Y), (self.Advance_end_Hitbox_X, self.Advance_end_hitbox_Y), self.color, -1)


#Main
class Main:
    def __init__(self):
        self.cap = cv.VideoCapture(0)
        self.base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')  

        self.options = vision.HandLandmarkerOptions(
        base_options=self.base_options,
         num_hands=1,
         running_mode=vision.RunningMode.VIDEO
        )  
        self.detector = vision.HandLandmarker.create_from_options(self.options)
        self.paddle = Paddle()
        self.ball = ball() 
        
          

        #check for camera
        if not self.cap.isOpened():
             print("camera cannot be accessed")
             exit()
   
    def run(self):
        while True:
            self.ret, self.frame = self.cap.read()
            width = self.cap.get(cv.CAP_PROP_FRAME_WIDTH)
            height = self.cap.get(cv.CAP_PROP_FRAME_HEIGHT)
            #check for frames
            if not self.ret:
                print("frames are not being red")
                break


            #change picture format
            self.BGRframe = cv.cvtColor(self.frame, cv.COLOR_BGR2RGB)   
            self.RGBframe = mp.Image(image_format=mp.ImageFormat.SRGB, data=self.BGRframe)
            self.timestamp = int(time.time() * 1000)

            self.result = self.detector.detect_for_video(self.RGBframe, self.timestamp)
            self.ball.move(self.frame,  width , height)
            
            for markers in self.result.hand_landmarks:
                for land_marks in markers:
                    h, w, _ = self.frame.shape  
                    x = int(land_marks.x * w)
                    y = int(land_marks.y * h)

                    index_f = markers[8]
                    index_x = int(index_f.x * w)
                    index_y = int(index_f.y * h)


                    self.paddle.move_paddle(self.frame, index_x , index_y)
                    self.ball.check_collsion(self.paddle.leftPaddleX, self.paddle.leftPaddleY, self.paddle.left_endX, self.paddle.EndY)
                    self.ball.central_collision(self.paddle.CenterPaddleX, self.paddle.CenterPaddleY, self.paddle.Center_endX, self.paddle.EndY)
                    self.ball.right_collision(self.paddle.RightPadlleX, self.paddle.RightPaddleY, self.paddle.Right_endX, self.paddle.EndY)
                    cv.circle(self.frame, (x, y), 5, (0, 255, 0), -1)
                    


            

            cv.imshow("CAMERA", self.frame)
            #code



            if cv.waitKey(1) == ord('q'):
                break 

            
        self.cap.release()
        cv.destroyAllWindows()    
                

        


               


main = Main()
main.run()











