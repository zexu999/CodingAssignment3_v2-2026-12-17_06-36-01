using Mujoco;
using UnityEngine;

// Thin wrapper around the imported UR5e: finds its MuJoCo joints/actuators by name,
// exposes the state vector [q (6), qd (6)] and writes joint-position targets to ctrl.
// Runs before every other CA3 script so Ready is up to date when they look at it.
[DefaultExecutionOrder(-20)]
public class ArmAgent : MonoBehaviour
{
    public int JointCount;
    public int StateSize;
    public int ActionSize;

    // UR5e has no gripper; left empty. Kept so the skeleton's interface is unchanged.
    public MjActuator gripper;
    public MjBody endEffectorBody;
    public Transform endEffector;
    public MjHingeJoint[] joints;
    public MjActuator[] actuators;

    // Names from mujoco_menagerie/universal_robots_ur5e/ur5e.xml (the importer keeps them).
    public string[] jointNames =
    {
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    };
    public string[] actuatorNames =
    {
        "shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3",
    };
    public string endEffectorBodyName = "wrist_3_link";
    public string endEffectorSiteName = "attachment_site";

    float[] action;
    float[] state;
    bool ready;

    public float[] CurrentAction => action;
    public bool Ready => ready;

    // Where Main Camera is placed when this component is added (editor only, see Reset).
    public bool frameCameraOnAdd = true;
    public Vector3 cameraPosition = new(0.7f, 0.65f, -0.7f);
    public Vector3 cameraLookAt = new(0f, 0.4f, 0f);

    void Awake()
    {
        CheckBaseTransform();
        InitializeJointsAndActuators();
    }

    // The MuJoCo model is built from the Unity transforms, so a base that was dragged in the
    // Scene view (e.g. into the floor) silently changes the physics. Fail loudly instead.
    void CheckBaseTransform()
    {
        var t = transform;
        if (t.position.sqrMagnitude > 1e-6f || (t.lossyScale - Vector3.one).sqrMagnitude > 1e-6f)
            Debug.LogError(
                $"ArmAgent: '{name}' was moved or scaled (position {t.position}, scale {t.lossyScale}). " +
                "The arm must stay at the origin with scale 1, otherwise it hits the floor and the rollout is wrong. " +
                "Reset its Transform (or re-import the MuJoCo scene) before recording.");
    }

#if UNITY_EDITOR
    // Called by the editor when the component is first added: frame the arm with Main Camera
    // so the Game view shows the whole workspace without manual camera setup.
    void Reset()
    {
        if (!frameCameraOnAdd)
            return;
        var cam = Camera.main;
        if (cam == null)
            return;
        UnityEditor.Undo.RecordObject(cam.transform, "Frame arm with Main Camera");
        cam.transform.position = cameraPosition;
        cam.transform.LookAt(cameraLookAt);
    }
#endif

    void FixedUpdate()
    {
        if (ready || joints == null || joints.Length == 0)
            return;
        // The MuJoCo scene is built after Awake; joint addresses are valid only once it exists.
        if (!MjScene.InstanceExists || !SceneReady())
            return;

        // Start from whatever the actuators currently command so nothing jumps on the first step.
        for (int i = 0; i < ActionSize; i++)
            action[i] = actuators[i].Control;
        ready = true;
    }

    unsafe bool SceneReady()
    {
        if (MjScene.Instance.Data == null)
            return false;
        foreach (var joint in joints)
            if (joint == null || joint.QposAddress < 0)
                return false;
        foreach (var actuator in actuators)
            if (actuator == null || actuator.MujocoId < 0)
                return false;
        return true;
    }

    public void InitializeJointsAndActuators()
    {
        if (joints == null || joints.Length != jointNames.Length || System.Array.IndexOf(joints, null) >= 0)
        {
            joints = new MjHingeJoint[jointNames.Length];
            for (int i = 0; i < jointNames.Length; i++)
                joints[i] = FindComponent<MjHingeJoint>(jointNames[i]);
        }
        if (actuators == null || actuators.Length != actuatorNames.Length || System.Array.IndexOf(actuators, null) >= 0)
        {
            actuators = new MjActuator[actuatorNames.Length];
            for (int i = 0; i < actuatorNames.Length; i++)
                actuators[i] = FindComponent<MjActuator>(actuatorNames[i]);
        }
        if (endEffectorBody == null)
            endEffectorBody = FindComponent<MjBody>(endEffectorBodyName);
        if (endEffector == null)
        {
            var site = FindComponent<MjSite>(endEffectorSiteName);
            endEffector = site != null ? site.transform
                : endEffectorBody != null ? endEffectorBody.transform : null;
        }

        JointCount = joints.Length;
        ActionSize = actuators.Length;
        StateSize = 2 * JointCount;
        action = new float[ActionSize];
        state = new float[StateSize];

        bool ok = JointCount > 0 && JointCount == ActionSize &&
                  System.Array.IndexOf(joints, null) < 0 &&
                  System.Array.IndexOf(actuators, null) < 0;
        if (!ok)
        {
            Debug.LogError("ArmAgent could not find every joint/actuator by name. " +
                           "Check jointNames/actuatorNames against the imported hierarchy.");
            enabled = false;
            return;
        }
        if (endEffectorBody == null)
            Debug.LogWarning("ArmAgent: end-effector body '" + endEffectorBodyName + "' not found.");
    }

    // Stores joint-position targets, clamped to each actuator's ctrlrange. Call ApplyAction to send them.
    public void SetAction(float[] targets)
    {
        if (action == null || targets == null)
            return;
        int count = Mathf.Min(ActionSize, targets.Length);
        for (int i = 0; i < count; i++)
        {
            float value = targets[i];
            var range = actuators[i].CommonParams.CtrlRange;
            if (actuators[i].CommonParams.CtrlLimited && range.y > range.x)
                value = Mathf.Clamp(value, range.x, range.y);
            action[i] = value;
        }
    }

    // Writes the stored targets straight into mjData.ctrl. The plugin only copies
    // MjActuator.Control into ctrl *after* mj_step, so setting Control alone would delay
    // the action by one physics step. Control is set too so that later sync keeps the same value.
    public unsafe void ApplyAction()
    {
        if (!ready)
            return;
        var data = MjScene.Instance.Data;
        for (int i = 0; i < ActionSize; i++)
        {
            actuators[i].Control = action[i];
            data->ctrl[actuators[i].MujocoId] = action[i];
        }
    }

    // State = [q_0..q_{n-1}, qd_0..qd_{n-1}], read directly from mjData (double -> float).
    public unsafe float[] Observe()
    {
        if (!ready)
            return state;
        var data = MjScene.Instance.Data;
        for (int i = 0; i < JointCount; i++)
        {
            state[i] = (float)data->qpos[joints[i].QposAddress];
            state[JointCount + i] = (float)data->qvel[joints[i].DofAddress];
        }
        return state;
    }

    public void CopyState(float[] destination)
    {
        var current = Observe();
        System.Array.Copy(current, destination, Mathf.Min(current.Length, destination.Length));
    }

    // Searches this object's children first, then the whole scene (the arm may not be our child).
    private T FindComponent<T>(string name) where T : Component
    {
        foreach (var component in GetComponentsInChildren<T>(true))
            if (component.name == name)
                return component;
        foreach (var component in FindObjectsByType<T>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (component.name == name)
                return component;
        return null;
    }
}
