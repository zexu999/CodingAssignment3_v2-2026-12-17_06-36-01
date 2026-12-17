using Mujoco;
using UnityEngine;

// Cartesian IK that turns a target Transform (e.g. a sphere you drag in the Scene view) into
// joint goals for the learned controller.
//
// Method: damped least squares (Levenberg-Marquardt) on the end-effector *position*, using the
// MuJoCo model of the arm for forward kinematics and the Jacobian (mj_jacSite):
//     dq = J^T (J J^T + lambda^2 I)^-1 e,     e = target - end effector
// The UR5e has 6 joints but a position target only fixes 3 numbers, so the remaining freedom
// is used to pull the arm gently toward its home posture (null-space term). Each physics step
// starts from the previous solution, so the goal moves smoothly while you drag the target.
// The solution is handed to ArmJointController as its goal; WorldModelController (the policy
// trained in the world model) then drives the arm there.
[DefaultExecutionOrder(-8)]
public class IkGoalProvider : MonoBehaviour
{
    public ArmAgent agent;
    public ArmJointController goals;
    public Transform target;

    public int iterations = 20;
    public float damping = 0.05f;
    [Range(0f, 1f)]
    public float nullSpaceGain = 0.05f;
    public float maxStepPerIteration = 0.2f;
    public float reachTolerance = 0.02f;

    // Colors the target green when reachable, red when the IK cannot get there.
    public bool colorTarget = true;
    public Color reachableColor = new(0.2f, 0.9f, 0.3f);
    public Color unreachableColor = new(0.95f, 0.25f, 0.2f);

    // Editor only: where Main Camera goes when this component is added: in front of the region the arm was
    // trained on (its "home" side), so the target sits between the camera and the arm.
    public Vector3 cameraPosition = new(0.45f, 0.65f, 1.05f);
    public Vector3 cameraLookAt = new(0f, 0.3f, 0.25f);

    public float LastError { get; private set; }
    public float[] Solution => solution;

    float[] solution;
    double[] savedQ;
    double[] jacp;
    float[] dq;
    MjSite site;
    Renderer targetRenderer;
    MaterialPropertyBlock block;
    bool warned;

    void Start()
    {
        if (agent == null)
            agent = GetComponent<ArmAgent>();
        if (goals == null)
            goals = GetComponent<ArmJointController>();
        if (agent == null || goals == null || target == null)
        {
            Debug.LogError("IkGoalProvider needs an ArmAgent, an ArmJointController and a Target transform.");
            enabled = false;
            return;
        }
        if (agent.endEffector != null)
            site = agent.endEffector.GetComponent<MjSite>();
        if (site == null)
        {
            Debug.LogError("IkGoalProvider needs ArmAgent.endEffector to be the MuJoCo site (attachment_site).");
            enabled = false;
            return;
        }
        foreach (var collider in target.GetComponentsInChildren<Collider>())
            if (collider.enabled && !warned)
            {
                Debug.LogWarning("IkGoalProvider: the target has a Collider; remove it so it cannot touch the arm.");
                warned = true;
            }
        targetRenderer = target.GetComponent<Renderer>();
        block = new MaterialPropertyBlock();
        Debug.Log("IkGoalProvider ready: drag '" + target.name + "' in the Scene view; " +
                  "green = reachable, red = out of reach.");
    }

    unsafe void FixedUpdate()
    {
        if (!agent.Ready || goals.CurrentTarget == null || !MjScene.InstanceExists)
            return;

        var scene = MjScene.Instance;
        var model = scene.Model;
        var data = scene.Data;
        int n = agent.JointCount;
        int nv = (int)model->nv;

        if (solution == null)
        {
            solution = new float[n];
            savedQ = new double[n];
            jacp = new double[3 * nv];
            dq = new float[n];
            // Start from the current goal (home on Play).
            System.Array.Copy(goals.CurrentTarget, solution, n);
        }

        for (int i = 0; i < n; i++)
            savedQ[i] = data->qpos[agent.joints[i].QposAddress];

        Vector3 goalMj = MjEngineTool.MjVector3(target.position);
        PreAlignBase(goalMj, model, data);
        float err = 0f;
        for (int it = 0; it < iterations; it++)
        {
            // Forward kinematics at the current IK estimate.
            for (int i = 0; i < n; i++)
                data->qpos[agent.joints[i].QposAddress] = solution[i];
            MujocoLib.mj_kinematics(model, data);
            MujocoLib.mj_comPos(model, data);

            double* p = data->site_xpos + 3 * site.MujocoId;
            float ex = goalMj.x - (float)p[0], ey = goalMj.y - (float)p[1], ez = goalMj.z - (float)p[2];
            err = Mathf.Sqrt(ex * ex + ey * ey + ez * ez);
            if (err < 1e-4f)
                break;

            fixed (double* jp = jacp)
                MujocoLib.mj_jacSite(model, data, jp, null, site.MujocoId);

            // A = J J^T + lambda^2 I (3x3), J columns picked at each joint's dof address.
            float a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
            for (int i = 0; i < n; i++)
            {
                int c = agent.joints[i].DofAddress;
                float j0 = (float)jacp[c], j1 = (float)jacp[nv + c], j2 = (float)jacp[2 * nv + c];
                a00 += j0 * j0; a01 += j0 * j1; a02 += j0 * j2;
                a11 += j1 * j1; a12 += j1 * j2; a22 += j2 * j2;
            }
            float l2 = damping * damping;
            a00 += l2; a11 += l2; a22 += l2;

            // Null-space posture term: pull toward home, minus the part that would move the end effector.
            // dq = J^T A^-1 (e - J z) + z,  with z = k (home - q)
            float z0 = 0, z1 = 0, z2 = 0;
            for (int i = 0; i < n; i++)
            {
                float z = nullSpaceGain * (goals.homeTargets[i] - solution[i]);
                dq[i] = z;
                int c = agent.joints[i].DofAddress;
                z0 += (float)jacp[c] * z; z1 += (float)jacp[nv + c] * z; z2 += (float)jacp[2 * nv + c] * z;
            }
            Solve3(a00, a01, a02, a11, a12, a22, ex - z0, ey - z1, ez - z2, out float y0, out float y1, out float y2);

            float norm = 0f;
            for (int i = 0; i < n; i++)
            {
                int c = agent.joints[i].DofAddress;
                dq[i] += (float)jacp[c] * y0 + (float)jacp[nv + c] * y1 + (float)jacp[2 * nv + c] * y2;
                norm += dq[i] * dq[i];
            }
            norm = Mathf.Sqrt(norm);
            float scale = norm > maxStepPerIteration ? maxStepPerIteration / norm : 1f;
            for (int i = 0; i < n; i++)
                solution[i] = Mathf.Clamp(solution[i] + scale * dq[i],
                    goals.jointRanges[i].x, goals.jointRanges[i].y);
        }
        LastError = err;

        // Put the real arm's configuration back before MuJoCo steps.
        for (int i = 0; i < n; i++)
            data->qpos[agent.joints[i].QposAddress] = savedQ[i];
        MujocoLib.mj_kinematics(model, data);

        goals.SetGoal(solution);

        if (colorTarget && targetRenderer != null)
        {
            var color = LastError <= reachTolerance ? reachableColor : unreachableColor;
            targetRenderer.GetPropertyBlock(block);
            block.SetColor("_BaseColor", color);
            block.SetColor("_Color", color);
            targetRenderer.SetPropertyBlock(block);
        }
    }

    // The gradient steps above only see local information: if the target is far around the
    // base they turn the first (vertical, shoulder_pan) joint the short way and can stop at its
    // joint limit. So first rotate that joint by the azimuth difference between target and end
    // effector, going around the other way when the short way leaves the joint range.
    unsafe void PreAlignBase(Vector3 goalMj, MujocoLib.mjModel_* model, MujocoLib.mjData_* data)
    {
        if (goalMj.x * goalMj.x + goalMj.y * goalMj.y < 0.01f)   // target above the base: no azimuth
            return;
        for (int i = 0; i < agent.JointCount; i++)
            data->qpos[agent.joints[i].QposAddress] = solution[i];
        MujocoLib.mj_kinematics(model, data);
        double* p = data->site_xpos + 3 * site.MujocoId;
        float delta = Mathf.DeltaAngle(
            Mathf.Atan2((float)p[1], (float)p[0]) * Mathf.Rad2Deg,
            Mathf.Atan2(goalMj.y, goalMj.x) * Mathf.Rad2Deg) * Mathf.Deg2Rad;
        if (Mathf.Abs(delta) < 0.3f)
            return;
        float lo = goals.jointRanges[0].x, hi = goals.jointRanges[0].y;
        float pan = solution[0] + delta;
        if (pan > hi) pan -= 2f * Mathf.PI;
        if (pan < lo) pan += 2f * Mathf.PI;
        solution[0] = Mathf.Clamp(pan, lo, hi);
    }

#if UNITY_EDITOR
    void Reset()
    {
        var cam = Camera.main;
        if (cam == null)
            return;
        UnityEditor.Undo.RecordObject(cam.transform, "Frame IK workspace with Main Camera");
        cam.transform.position = cameraPosition;
        cam.transform.LookAt(cameraLookAt);
    }
#endif

    // Solves the symmetric 3x3 system [a00 a01 a02; a01 a11 a12; a02 a12 a22] y = b.
    static void Solve3(float a00, float a01, float a02, float a11, float a12, float a22,
                       float b0, float b1, float b2, out float y0, out float y1, out float y2)
    {
        float c00 = a11 * a22 - a12 * a12;
        float c01 = a02 * a12 - a01 * a22;
        float c02 = a01 * a12 - a02 * a11;
        float det = a00 * c00 + a01 * c01 + a02 * c02;
        float inv = 1f / det;
        float c11 = a00 * a22 - a02 * a02;
        float c12 = a01 * a02 - a00 * a12;
        float c22 = a00 * a11 - a01 * a01;
        y0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
        y1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
        y2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
    }
}
