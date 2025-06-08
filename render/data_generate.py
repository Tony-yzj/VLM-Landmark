try:
    from OpenGL.GL import *
    from glfw.GLFW import *
    
    from glfw import _GLFWwindow as GLFWwindow

    from glfw import SAMPLES

    import PIL
    
    import glm

    import assimp_py

except ImportError:
    import requirements

    from OpenGL.GL import *
    from glfw.GLFW import *
    
    from glfw import _GLFWwindow as GLFWwindow

    from glfw import SAMPLES

    import PIL
    
    import glm

    import assimp_py


from shader_m import Shader
from camera import Camera, Camera_Movement
from model import Model
import numpy as np
import platform, ctypes, os, random
import sys
sys.path.append("./face-recognition/")
from recognize import face_recognize
import json
import gc

# settings
SCR_WIDTH = 800
SCR_HEIGHT = 600

# camera
camera = Camera(glm.vec3(0.0, 0.0, 3.0))
lastX = SCR_WIDTH / 2.0
lastY = SCR_HEIGHT / 2.0
firstMouse = True

# timing
deltaTime = 0.0
lastFrame = 0.0

def generate_random_sh_coeffs(order=2, metalic=0.3, roughness=0.5):
    coeffs = []
    for l in range(order + 1):
        energy_decay = 1.0 / ((l + 1)**2 * (1 + 5 * roughness))
        base_std = np.sqrt(0.6 * energy_decay)
        for m in range(-l, l + 1):
            real_part = np.random.normal(0, base_std)
            imag_part = np.random.normal(0, base_std) if m != 0 else 0
            # 金属度影响RGB衰减比例（非金属保留漫反射）
            rgb_ratio = np.array([1.0 - 0.7*metalic, 0.9 - 0.6*metalic, 0.8 - 0.5*metalic])
            coeff = (real_part + 1j*imag_part) * rgb_ratio
            coeffs.append(coeff)
    return np.array(coeffs[: (order+1)**2])
        

def main() -> int:
    global deltaTime, lastFrame

    # glfw: initialize and configure
    # ------------------------------
    glfwInit()
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3)
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3)
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE)

    if (platform.system() == "Darwin"): # APPLE
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE)
    
    glfwWindowHint(SAMPLES, 4)

    # glfw window creation
    # --------------------
    window = glfwCreateWindow(SCR_WIDTH, SCR_HEIGHT, "LearnOpenGL", None, None)
    if (window == None):

        print("Failed to create GLFW window")
        glfwTerminate()
        return -1

    glfwMakeContextCurrent(window)
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback)
    glfwSetCursorPosCallback(window, mouse_callback)
    glfwSetScrollCallback(window, scroll_callback)

    # tell GLFW to capture our mouse
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED)

    # configure global opengl state
    # -----------------------------
    glEnable(GL_DEPTH_TEST)

    # MSAA enable
    # -----------
    glEnable(GL_MULTISAMPLE)

    # build and compile shaders
    # -------------------------
    ourShader = Shader("./render/1.model_loading.vs", "./render/1.model_loading.fs")
    # load models
    # -----------

    json_configs = []
    MODEL_RESOURCE_PATH = "./output/"
    DATASET_ROOT = "./dataset/face_train/"

    for face_dir in os.listdir(MODEL_RESOURCE_PATH):
        if not face_dir.startswith("generated"):
            print("skip", face_dir)
            continue

        if os.path.exists(DATASET_ROOT + "annotation/" + face_dir + ".npy") and os.path.exists(DATASET_ROOT + "images/" + face_dir + ".png"):
            print("exist", face_dir)
            width, height = glfwGetFramebufferSize(window)
            json_config = {
                "image_path": os.path.join(DATASET_ROOT, "images", face_dir+".png"),
                "landmark_path": os.path.join(DATASET_ROOT, "annotation/", face_dir+".npy"),
                "width": width,
                "height": height,
            }

            json_configs.append(json_config)
            continue

        face_path = os.path.join(MODEL_RESOURCE_PATH, face_dir, "face.obj")
        landmark = np.load(os.path.join(MODEL_RESOURCE_PATH, face_dir, "landmarks.npy"))
        ourModel = Model(face_path)

        # shCoeffs = [
        #         [0.79, 0.44, 0.54], [-0.34, 0.57, 0.12],
        #         [0.29, 0.38, 0.13], [-0.23, 0.27, 0.08],
        #         [0.07, 0.15, 0.03], [-0.12, 0.18, 0.06],
        #         [0.04, 0.09, 0.02], [-0.10, 0.12, 0.04],
        #         [0.03, 0.05, 0.01]
        #     ]

        shCoeffs = generate_random_sh_coeffs(order=2)

        # per-frame time logic
        # --------------------
        currentFrame = glfwGetTime()
        deltaTime = currentFrame - lastFrame
        lastFrame = currentFrame

        # input
        # -----
        processInput(window)

        # render
        # ------
        color_r = random.uniform(0.0, 1.0)
        color_g = random.uniform(0.0, 1.0)
        color_b = random.uniform(0.0, 1.0)
        glClearColor(color_r, color_g, color_b, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # don't forget to enable shader before setting uniforms
        ourShader.use()

        # view/projection transformations
        projection = glm.perspective(glm.radians(camera.Zoom), SCR_WIDTH / SCR_HEIGHT, 0.1, 100.0)
        view = camera.GetViewMatrix()
        ourShader.setMat4("projection", projection)
        ourShader.setMat4("view", view)

        # render the loaded model
        rotation_angle = random.uniform(-30, 30)
        rotation_axis = glm.vec3(0.0, 1.0, 0.0)
        translate_x = random.uniform(-1, 1)
        translate_y = random.uniform(-0.1, 0.1)
        model = glm.mat4(1.0)
        # model = glm.rotate(model, glm.radians(-80.0), glm.vec3(0.0, 1.0, 0.0)) # rotate it around the Y axis; 
        # model = glm.rotate(model, glm.radians(-20.0), glm.vec3(0.0, 0.0, 1.0))
        model = glm.rotate(model, glm.radians(rotation_angle), rotation_axis)
        model = glm.translate(model, glm.vec3(translate_x, -2+translate_y, 0.0)) # translate it down so it's at the center of the scene
        model = glm.scale(model, glm.vec3(4.5, 4.5, 4.5))	# it's a bit too big for our scene, so scale it down
        ourShader.setMat4("model", model)
        
        # Spherical coordinates
        ourShader.setVec3Array("SHCoeffs", shCoeffs)
        normal_matrix = glm.transpose(glm.inverse(glm.mat3(model)))
        ourShader.setMat3("normalMatrix", normal_matrix)

        ourModel.Draw(ourShader)
        
        # save the framebuffer to a file
        width, height = glfwGetFramebufferSize(window)
        glReadBuffer(GL_BACK)
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        pixels = glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE)
        image = PIL.Image.frombytes("RGBA", (width, height), pixels)
        image = image.transpose(PIL.Image.FLIP_TOP_BOTTOM)  # Flip the image vertically
        output_dir = os.path.join(DATASET_ROOT, "images/")
        os.makedirs(output_dir, exist_ok=True) 
        os.makedirs(DATASET_ROOT+"annotation/", exist_ok=True) 
        image.save(os.path.join(output_dir, face_dir+".png"))

        is_valid = face_recognize(os.path.join(output_dir, face_dir+".png"), DATASET_ROOT+"annotation/"+face_dir+".npy")

        if(is_valid == -1):
            os.remove(os.path.join(output_dir, face_dir+".png"))
            print("Invalid face, remove", face_dir)
            continue
        
        json_config = {
            "image_path": os.path.join(output_dir, face_dir+".png"),
            "landmark_path": os.path.join(DATASET_ROOT, "annotation/", face_dir+".npy"),
            "width": width,
            "height": height,
        }

        json_configs.append(json_config)
        del ourModel
        gc.collect() 

        # glfw: swap buffers and poll IO events (keys pressed/released, mouse moved etc.)
        # -------------------------------------------------------------------------------
        glfwSwapBuffers(window)
        glfwPollEvents()

    # glfw: terminate, clearing all previously allocated GLFW resources.
    # ------------------------------------------------------------------
    glfwTerminate()
    with open(os.path.join(DATASET_ROOT, "train.json"), "w") as f:
        json.dump(json_configs, f, indent=4)
    return 0

# process all input: query GLFW whether relevant keys are pressed/released this frame and react accordingly
# ---------------------------------------------------------------------------------------------------------
def processInput(window: GLFWwindow) -> None:

    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS):
        glfwSetWindowShouldClose(window, True)

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS):
        camera.ProcessKeyboard(Camera_Movement.FORWARD, deltaTime)
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS):
        camera.ProcessKeyboard(Camera_Movement.BACKWARD, deltaTime)
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS):
        camera.ProcessKeyboard(Camera_Movement.LEFT, deltaTime)
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS):
        camera.ProcessKeyboard(Camera_Movement.RIGHT, deltaTime)

# glfw: whenever the window size changed (by OS or user resize) this callback function executes
# ---------------------------------------------------------------------------------------------
def framebuffer_size_callback(window: GLFWwindow, width: int, height: int) -> None:

    # make sure the viewport matches the new window dimensions note that width and 
    # height will be significantly larger than specified on retina displays.
    glViewport(0, 0, width, height)

# glfw: whenever the mouse moves, this callback is called
# -------------------------------------------------------
def mouse_callback(window: GLFWwindow, xpos: float, ypos: float) -> None:
    global lastX, lastY, firstMouse
    
    if (firstMouse):

        lastX = xpos
        lastY = ypos
        firstMouse = False

    xoffset = xpos - lastX
    yoffset = lastY - ypos # reversed since y-coordinates go from bottom to top

    lastX = xpos
    lastY = ypos

    camera.ProcessMouseMovement(xoffset, yoffset)

# glfw: whenever the mouse scroll wheel scrolls, this callback is called
# ----------------------------------------------------------------------
def scroll_callback(window: GLFWwindow, xoffset: float, yoffset: float) -> None:

    camera.ProcessMouseScroll(yoffset)


main()
