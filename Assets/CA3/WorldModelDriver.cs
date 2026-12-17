using System.Collections.Generic;
using Mujoco;
using Unity.InferenceEngine;
using UnityEngine;

// Runs the learned dynamics model (dynamics.onnx) next to the real MuJoCo arm:
// - a translucent "ghost" arm is posed at the state the world model imagines,
// - a line shows the end-effector path the model forecasts for the next `horizon` steps,
// - a second line joins the ghost and real end effectors (the current model error).
// Runs before MjScene (order 0) so it sees the same s_t / a_t that this mj_step uses.
[DefaultExecutionOrder(-2)]
public class WorldModelDriver : MonoBehaviour
{
    public ArmAgent agent;
    public ArmJointController controller;
    public WorldModelController policy;
    public ModelAsset modelAsset;
    public TextAsset normJson;
    // Optional. Left empty, a visual-only copy of the real arm is built at runtime.
    public Transform ghostArm;
    public Transform ghostMarker;
    public LineRenderer forecast;
    public LineRenderer deviation;
    // Optional. Left empty, translucent / unlit materials are created at runtime.
    public Material ghostMaterial;
    public Material lineMaterial;

    public int horizon = 100;
    public int ghostInterval = 3000;
    [Range(0f, 0.25f)]
    public float softCorrection = 0.05f;
    public float maxJointError = 0.2f;
    public int forecastInterval = 10;
    public bool drawForecast = true;
    // Forecast points closer than this (m) are merged, so a resting arm draws no line.
    public float forecastMinSpacing = 0.005f;

    public Color ghostColor = new(0.3f, 0.8f, 1f, 0.35f);
    public Color forecastColor = new(1f, 0.75f, 0.1f, 1f);
    public Color deviationColor = new(1f, 0.2f, 0.2f, 1f);

    int FeatureSize => agent != null ? agent.StateSize + agent.ActionSize : 0;

    struct GhostPart
    {
        public MjGeom source;
        public Transform ghost;
        public Matrix4x4 geomToMesh;
        public bool calibrated;
    }

    Worker worker;
    DynamicsNorm norm;
    Tensor<float> input;
    float[] features;
    float[] actionBuffer;
    float[] realState;
    double[] savedQ;
    GhostPart[] ghostParts = System.Array.Empty<GhostPart>();
    float[] ghostState;
    float[] simulated;
    float[] predicted;
    float[] forecastScratch;
    float[] forecastAction;
    float[] rawBuffer;
    Vector3[] points;
    Vector3[] smoothPoints;
    Vector3[] linePoints;
    int ghostSteps;
    int forecastSteps;
    bool ready;
    bool ghostCalibrated;
    bool ownsGhostInstance;
    bool ownsForecast;
    bool ownsDeviation;
    bool needsReanchor;
    Transform ghostPrefab;

    void Awake()
    {
        if (agent == null)
            agent = GetComponent<ArmAgent>();
        if (controller == null)
            controller = GetComponent<ArmJointController>();
        if (policy == null)
            policy = GetComponent<WorldModelController>();
        ghostPrefab = ghostArm;
    }

    void OnEnable()
    {
        if (ready)
            return;

        if (agent == null || modelAsset == null || normJson == null)
        {
            Debug.LogError("WorldModelDriver needs the agent, dynamics.onnx, and norm.json.");
            enabled = false;
            return;
        }
        // The MuJoCo scene (and so the agent) only becomes ready after the first physics
        // step, which is later than OnEnable on Play. Initialize() runs from FixedUpdate then.
        if (agent.Ready)
            Initialize();
    }

    void Initialize()
    {
        // Initialize arrays
        features = new float[FeatureSize];
        actionBuffer = new float[agent.ActionSize];
        realState = new float[agent.StateSize];
        savedQ = new double[agent.JointCount];
        ghostState = new float[agent.StateSize];
        simulated = new float[agent.StateSize];
        predicted = new float[agent.StateSize];
        forecastScratch = new float[agent.StateSize];
        forecastAction = new float[agent.ActionSize];
        rawBuffer = new float[agent.ActionSize];

        // Load the norm.json file
        norm = JsonUtility.FromJson<DynamicsNorm>(normJson.text);
        if (norm == null ||
            norm.x_mean == null || norm.x_mean.Length != FeatureSize ||
            norm.y_mean == null || norm.y_mean.Length != agent.StateSize)
        {
            Debug.LogError(
                "norm.json does not match StateSize=" + agent.StateSize +
                " ActionSize=" + agent.ActionSize + ".");
            enabled = false;
            return;
        }

        // Create the worker
        worker = new Worker(ModelLoader.Load(modelAsset), BackendType.CPU);
        // Create the input tensor
        input = new Tensor<float>(new TensorShape(1, FeatureSize), features);
        // Create the visuals
        CreateVisuals();
        needsReanchor = true;
        ready = true;
        Debug.Log("WorldModelDriver ready: ghost arm shows the world model's imagined state; " +
                  "yellow line = forecast end-effector path, red line = ghost vs real end effector.");
    }

    unsafe void FixedUpdate()
    {
        if (!enabled || agent == null || !agent.Ready || !MjScene.InstanceExists || MjScene.Instance.Data == null)
            return;
        if (!ready)
        {
            Initialize();
            if (!ready)
                return;
        }

        // Copy the real state to the ghost state
        agent.CopyState(realState);
        // Reanchor the ghost state if enough time has passed, or the joint error is too high
        if (needsReanchor || ghostSteps >= ghostInterval || JointError(ghostState, realState) > maxJointError)
            Reanchor();

        // The ghost is fed the action the real arm executes this step (set by ArmJointController
        // or WorldModelController, which run before this script), so the only difference
        // between ghost and real arm is the world model's prediction error.
        System.Array.Copy(agent.CurrentAction, actionBuffer, agent.ActionSize);
        // Predict the next state
        Predict(ghostState, actionBuffer, predicted);
        // Update the ghost state with the predicted state
        for (int i = 0; i < agent.StateSize; i++)
            ghostState[i] = predicted[i];
        // Blend the predicted state with the real state for some correction
        float keep = 1f - softCorrection;
        for (int i = 0; i < agent.StateSize; i++)
            ghostState[i] = keep * ghostState[i] + softCorrection * realState[i];

        ghostSteps++;

        // Pose the ghost meshes to the imagined state
        PlaceGhost(ghostState);
        // Show the forecast if the forecast interval is reached
        if (drawForecast && forecastSteps % Mathf.Max(1, forecastInterval) == 0)
            ShowForecast(ghostState);
        // Increment the forecast steps
        forecastSteps++;
        // Show the deviation
        ShowDeviation();
    }

    void CreateVisuals()
    {
        horizon = Mathf.Max(1, horizon);
        forecastInterval = Mathf.Max(1, forecastInterval);
        points = new Vector3[horizon + 1];
        smoothPoints = new Vector3[horizon + 1];
        linePoints = new Vector3[horizon + 1];
        if (ghostMaterial == null)
            ghostMaterial = MakeTransparentMaterial(ghostColor);
        if (lineMaterial == null)
            lineMaterial = MakeLineMaterial();
        // Build the ghost arm
        BuildGhostArm();

        // Create the forecast line
        if (forecast == null)
        {
            var go = new GameObject("ArmForecast");
            forecast = go.AddComponent<LineRenderer>();
            forecast.widthMultiplier = 0.015f;
            forecast.positionCount = points.Length;
            ownsForecast = true;
        }

        // Set the material for the forecast line
        if (lineMaterial != null)
            forecast.sharedMaterial = lineMaterial;
        forecast.startColor = forecast.endColor = forecastColor;
        forecast.useWorldSpace = true;
        forecast.numCornerVertices = 6;   // rounded joins/ends instead of mitre spikes
        forecast.numCapVertices = 6;
        forecast.enabled = drawForecast;
        // Set the position count for the forecast line
        forecast.positionCount = points.Length;

        // Create the deviation line
        if (deviation == null)
        {
            var go = new GameObject("ArmDeviation");
            deviation = go.AddComponent<LineRenderer>();
            deviation.widthMultiplier = 0.012f;
            deviation.positionCount = 2;
            ownsDeviation = true;
        }
        // Set the material for the deviation line
        if (lineMaterial != null)
            deviation.sharedMaterial = lineMaterial;
        deviation.startColor = deviation.endColor = deviationColor;
        deviation.useWorldSpace = true;
        deviation.numCapVertices = 6;
        deviation.enabled = true;
    }

    static Material MakeTransparentMaterial(Color color)
    {
        var shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null)
            shader = Shader.Find("Sprites/Default");
        var material = new Material(shader) { name = "GhostMaterial (runtime)" };
        // URP Unlit, Surface Type = Transparent, Blend = Alpha.
        material.SetFloat("_Surface", 1f);
        material.SetFloat("_Blend", 0f);
        material.SetFloat("_SrcBlend", (float)UnityEngine.Rendering.BlendMode.SrcAlpha);
        material.SetFloat("_DstBlend", (float)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
        material.SetFloat("_ZWrite", 0f);
        material.SetOverrideTag("RenderType", "Transparent");
        material.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
        material.renderQueue = (int)UnityEngine.Rendering.RenderQueue.Transparent;
        material.SetColor("_BaseColor", color);
        material.color = color;
        return material;
    }

    static Material MakeLineMaterial()
    {
        // Sprites/Default multiplies by the LineRenderer's vertex colors.
        var shader = Shader.Find("Sprites/Default");
        if (shader == null)
            shader = Shader.Find("Universal Render Pipeline/Unlit");
        return new Material(shader) { name = "LineMaterial (runtime)" };
    }

    void BuildGhostArm()
    {
        // If the ghost prefab is not set, use the ghost arm
        if (ghostPrefab == null)
            ghostPrefab = ghostArm;

        if (ghostPrefab == null)
        {
            // No prefab assigned: clone this arm's visual hierarchy.
            ghostArm = InstantiateGhostVisual(gameObject);
            ownsGhostInstance = true;
        }
        // Create a new instance of the ghost prefab in the scene
        else if (!ghostPrefab.gameObject.scene.IsValid())
        {
            ghostArm = InstantiateGhostVisual(ghostPrefab.gameObject);
            ownsGhostInstance = true;
        }
        else
        {
            ghostArm = ghostPrefab;
            StripGhostMuJoCo(ghostArm.gameObject);
            ownsGhostInstance = false;
        }

        // Create the transform for the ghost end effector
        if (ghostMarker == null)
        {
            var marker = new GameObject("ArmGhostEE");
            marker.transform.SetParent(ghostArm, false);
            ghostMarker = marker.transform;
        }

        // Set the material for the ghost arm
        if (ghostMaterial != null)
        {
            foreach (var renderer in ghostArm.GetComponentsInChildren<MeshRenderer>(true))
            {
                renderer.sharedMaterial = ghostMaterial;
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                renderer.receiveShadows = false;
            }
        }

        // Map real MjGeoms to the same-named transforms on the prefab
        var parts = new List<GhostPart>();
        foreach (var geom in GetComponentsInChildren<MjGeom>(true))
        {
            var renderer = geom.GetComponent<MeshRenderer>();
            var filter = geom.GetComponent<MeshFilter>();
            if (renderer == null || filter == null || filter.sharedMesh == null || !renderer.enabled)
                continue;

            // Find the child transform with the same name as the MjGeom
            var ghostTransform = FindChild(ghostArm, geom.name);
            if (ghostTransform == null)
                continue;

            // Add the ghost part to the list
            parts.Add(new GhostPart
            {
                source = geom,
                ghost = ghostTransform,
                geomToMesh = Matrix4x4.identity,
                calibrated = false,
            });
        }

        // Set the ghost parts array to the list of ghost parts found
        ghostParts = parts.ToArray();
        ghostCalibrated = false;
        if (ghostParts.Length == 0)
            Debug.LogWarning(
                "WorldModelDriver found no name-matched geoms between the real arm and ghost prefab.");
    }

    static Transform InstantiateGhostVisual(GameObject source)
    {
        // Instantiate under an inactive holder so no Awake/OnEnable runs on the copy:
        // copied MuJoCo components would otherwise register with MjScene and rebuild the
        // physics, and copied CA3 scripts (ArmAgent, this driver, ...) would start running.
        var holder = new GameObject("GhostHolder");
        holder.SetActive(false);
        var instance = Instantiate(source, holder.transform);
        instance.name = source.name + " (Ghost)";

        // Remove the MuJoCo components (and every other script) from the instance
        StripGhostMuJoCo(instance);

        instance.transform.SetParent(null, true);
        Destroy(holder);
        // Set the instance to active
        instance.SetActive(true);
        return instance.transform;
    }

    static void StripGhostMuJoCo(GameObject root)
    {
        // Remove the MjMeshFilter components from the instance
        foreach (var meshFilter in root.GetComponentsInChildren<MjMeshFilter>(true))
            DestroyImmediate(meshFilter);

        // Remove the MjGlobalSettings components from the instance
        foreach (var settings in root.GetComponentsInChildren<MjGlobalSettings>(true))
            DestroyImmediate(settings);

        // Remove the MjComponent components from the instance
        foreach (var component in root.GetComponentsInChildren<MjComponent>(true))
            DestroyImmediate(component);

        // Remove any remaining scripts (ArmAgent, controllers, this driver, ...): the ghost is
        // only meshes. Repeat because RequireComponent can block removal order.
        for (int pass = 0; pass < 4; pass++)
            foreach (var behaviour in root.GetComponentsInChildren<MonoBehaviour>(true))
                DestroyImmediate(behaviour);

        // Disable the colliders on the instance
        foreach (var collider in root.GetComponentsInChildren<Collider>(true))
            collider.enabled = false;
    }

    static Transform FindChild(Transform root, string name)
    {
        if (root.name == name)
            return root;
        for (int i = 0; i < root.childCount; i++)
        {
            var found = FindChild(root.GetChild(i), name);
            if (found != null)
                return found;
        }
        return null;
    }

    // The action fed to the world model while forecasting from an imagined state:
    // with the learned controller active, its output for that state and the current goal,
    // smoothed from the previous imagined action exactly as on the real arm (closed loop in
    // imagination); otherwise the current joint goal (what ArmJointController sends).
    void FillAction(float[] state, float[] previousAction, float[] destination)
    {
        if (policy != null && policy.isActiveAndEnabled)
        {
            policy.ActionFrom(state, rawBuffer);
            policy.SmoothStep(previousAction, rawBuffer, destination);
        }
        else if (controller != null && controller.CurrentTarget != null)
            controller.ActionFrom(destination);
        else
            System.Array.Copy(previousAction, destination, agent.ActionSize);
    }

    void Reanchor()
    {
        System.Array.Copy(realState, ghostState, agent.StateSize);
        ghostSteps = 0;
        needsReanchor = false;
    }

    float JointError(float[] ghost, float[] real)
    {
        float sum = 0f;
        for (int i = 0; i < agent.ActionSize; i++)
        {
            float error = ghost[i] - real[i];
            sum += error * error;
        }
        return Mathf.Sqrt(sum / agent.ActionSize);
    }

    // next = state + denormalize(model(normalize([state, action]))), same as predict_delta in train.py.
    void Predict(float[] state, float[] action, float[] next)
    {
        int s = agent.StateSize;
        for (int i = 0; i < s; i++)
            features[i] = (state[i] - norm.x_mean[i]) / norm.x_std[i];
        for (int i = 0; i < agent.ActionSize; i++)
            features[s + i] = (action[i] - norm.x_mean[s + i]) / norm.x_std[s + i];

        input.Upload(features);
        worker.Schedule(input);
        var output = worker.PeekOutput() as Tensor<float>;
        var delta = output.DownloadToArray();
        for (int i = 0; i < s; i++)
            next[i] = state[i] + delta[i] * norm.y_std[i] + norm.y_mean[i];
    }

    unsafe void PlaceGhost(float[] state)
    {
        if (ghostParts.Length == 0)
            return;

        // Get the real arm's scene and data from the MjScene instance
        var scene = MjScene.Instance;
        var data = scene.Data;

        // If the ghost is not calibrated yet, calibrate the offsets. geom_xpos/xmat are only
        // filled once kinematics has run, which is not guaranteed on the very first step,
        // so run FK on the real qpos first (the Unity transforms already match that qpos).
        if (!ghostCalibrated)
        {
            MujocoLib.mj_kinematics(scene.Model, data);
            CalibrateGhostOffsets(data);
        }

        // Save the joint positions of the real arm
        for (int i = 0; i < agent.JointCount; i++)
            savedQ[i] = data->qpos[agent.joints[i].QposAddress];

        // Apply the joint state to the data
        ApplyJointStateNoRestore(state, scene, data);

        // Loop through the ghost parts and update the position and rotation of the ghost
        for (int i = 0; i < ghostParts.Length; i++)
        {
            // Get the ghost part
            var part = ghostParts[i];
            // Get the world matrix of the geom
            var geomPose = GeomWorldMatrix(data, part.source.MujocoId);
            // Get the local to world matrix of the geom
            var meshPose = geomPose * part.geomToMesh;
            // Set the position and rotation of the ghost
            part.ghost.SetPositionAndRotation(meshPose.GetPosition(), meshPose.rotation);
        }

        // Update the ghost marker position and rotation
        if (ghostMarker != null && agent.endEffectorBody != null)
        {
            // Get the position and rotation of the end effector from the data
            ghostMarker.position = MjEngineTool.UnityVector3(
                data->xpos + 3 * agent.endEffectorBody.MujocoId);
            // Get the rotation of the end effector from the data
            ghostMarker.rotation = MjEngineTool.UnityQuaternion(
                MjEngineTool.MjQuaternionAtEntry(data->xquat, agent.endEffectorBody.MujocoId));
        }

        // Restore the MuJoCo state to the real arm's state
        for (int i = 0; i < agent.JointCount; i++)
            data->qpos[agent.joints[i].QposAddress] = savedQ[i];
        // Run FK to update the positions of the geoms
        MujocoLib.mj_kinematics(scene.Model, data);
    }

    unsafe void CalibrateGhostOffsets(MujocoLib.mjData_* data)
    {
        // Loop through the ghost parts and calibrate the offsets from the real arm
        for (int i = 0; i < ghostParts.Length; i++)
        {
            // Get the ghost part
            var part = ghostParts[i];
            // Get the world matrix of the geom
            var geomPose = GeomWorldMatrix(data, part.source.MujocoId);
            // Get the local to world matrix of the geom
            var meshPose = part.source.transform.localToWorldMatrix;
            // Calculate the offset between the geom and the mesh
            part.geomToMesh = geomPose.inverse * meshPose;
            // Set the calibrated flag to true
            part.calibrated = true;
            // Update the ghost part
            ghostParts[i] = part;
        }

        ghostCalibrated = true;
    }

    unsafe static Matrix4x4 GeomWorldMatrix(MujocoLib.mjData_* data, int geomId)
    {
        // Get the position and rotation of the geom from the data
        var position = MjEngineTool.UnityVector3(MjEngineTool.MjVector3AtEntry(data->geom_xpos, geomId));
        // Get the rotation of the geom from the data
        var rotation = MjEngineTool.UnityQuaternionFromMatrix(
            MjEngineTool.MjMatrixAtEntry(data->geom_xmat, geomId));
        // Return the transform of the geom
        return Matrix4x4.TRS(position, rotation, Vector3.one);
    }

    void ShowDeviation()
    {
        if (deviation == null || ghostMarker == null || agent.endEffectorBody == null)
            return;
        // Set the positions of the deviation line
        deviation.SetPosition(0, ghostMarker.position);
        // Compare like with like: the ghost marker sits on the end-effector *body* (xpos), so use
        // the real body too (the attachment_site is 10 cm further out on the UR5e).
        deviation.SetPosition(1, agent.endEffectorBody.transform.position);
    }

    // Imagine `horizon` steps ahead from the ghost state (actions from FillAction, i.e. the
    // current goal or the learned controller) and draw the end-effector path through FK.
    unsafe void ShowForecast(float[] state)
    {
        if (forecast == null || agent.endEffectorBody == null)
            return;

        var scene = MjScene.Instance;
        var data = scene.Data;

        for (int i = 0; i < agent.JointCount; i++)
            savedQ[i] = data->qpos[agent.joints[i].QposAddress];

        System.Array.Copy(state, simulated, agent.StateSize);
        System.Array.Copy(agent.CurrentAction, forecastAction, agent.ActionSize);
        points[0] = EndEffectorFromJointsNoRestore(simulated, scene, data);
        for (int t = 1; t <= horizon; t++)
        {
            FillAction(simulated, forecastAction, actionBuffer);
            System.Array.Copy(actionBuffer, forecastAction, agent.ActionSize);
            Predict(simulated, actionBuffer, forecastScratch);
            System.Array.Copy(forecastScratch, simulated, agent.StateSize);
            points[t] = EndEffectorFromJointsNoRestore(simulated, scene, data);
        }
        int count = SmoothForecast();
        forecast.positionCount = count;
        for (int i = 0; i < count; i++)
            forecast.SetPosition(i, linePoints[i]);

        for (int i = 0; i < agent.JointCount; i++)
            data->qpos[agent.joints[i].QposAddress] = savedQ[i];
        MujocoLib.mj_kinematics(scene.Model, data);
    }

    // The raw per-step forecast wiggles by millimetres (each step is a separate network
    // prediction), and a LineRenderer draws spikes on tiny zig-zag segments. Smooth the path
    // (two passes of a 3-point average, ends kept) and drop points closer than
    // forecastMinSpacing. Returns how many points of linePoints to draw (0 = arm at rest).
    int SmoothForecast()
    {
        int n = points.Length;
        System.Array.Copy(points, smoothPoints, n);
        for (int pass = 0; pass < 2; pass++)
        {
            Vector3 prev = smoothPoints[0];
            for (int i = 1; i < n - 1; i++)
            {
                Vector3 cur = smoothPoints[i];
                smoothPoints[i] = (prev + cur + smoothPoints[i + 1]) / 3f;
                prev = cur;
            }
        }

        int count = 0;
        linePoints[count++] = smoothPoints[0];
        float minSq = forecastMinSpacing * forecastMinSpacing;
        for (int i = 1; i < n; i++)
            if ((smoothPoints[i] - linePoints[count - 1]).sqrMagnitude >= minSq)
                linePoints[count++] = smoothPoints[i];
        return count >= 2 ? count : 0;
    }

    unsafe void ApplyJointStateNoRestore(float[] state, MjScene scene, MujocoLib.mjData_* data)
    {
        // Apply the world model's state to the data
        for (int i = 0; i < agent.JointCount; i++)
            data->qpos[agent.joints[i].QposAddress] = state[i];
        // Run FK to update the positions of the geoms
        MujocoLib.mj_kinematics(scene.Model, data);
    }

    unsafe Vector3 EndEffectorFromJointsNoRestore(float[] state, MjScene scene, MujocoLib.mjData_* data)
    {
        // Apply the world model's state to the data
        ApplyJointStateNoRestore(state, scene, data);
        // Get the position of the end effector from the data
        return MjEngineTool.UnityVector3(
            data->xpos + 3 * agent.endEffectorBody.MujocoId);
    }

    void OnDisable()
    {
        DisposeModel();
        TeardownVisuals();
        ready = false;
    }

    void OnDestroy()
    {
        DisposeModel();
        TeardownVisuals();
        ready = false;
    }

    void DisposeModel()
    {
        if (input != null)
        {
            input.Dispose();
            input = null;
        }
        if (worker != null)
        {
            worker.Dispose();
            worker = null;
        }
    }

    void TeardownVisuals()
    {
        if (ownsForecast && forecast != null)
        {
            Destroy(forecast.gameObject);
            forecast = null;
            ownsForecast = false;
        }
        else if (forecast != null)
        {
            forecast.enabled = false;
        }

        if (ownsDeviation && deviation != null)
        {
            Destroy(deviation.gameObject);
            deviation = null;
            ownsDeviation = false;
        }
        else if (deviation != null)
        {
            deviation.enabled = false;
        }

        if (ownsGhostInstance && ghostArm != null)
        {
            Destroy(ghostArm.gameObject);
            ghostArm = ghostPrefab;
            ghostMarker = null;
            ownsGhostInstance = false;
        }
        else if (ghostArm != null)
        {
            ghostArm.gameObject.SetActive(false);
        }

        ghostParts = System.Array.Empty<GhostPart>();
        ghostCalibrated = false;
    }
}

[System.Serializable]
public class DynamicsNorm
{
    public float[] x_mean;
    public float[] x_std;
    public float[] y_mean;
    public float[] y_std;
}
