using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

namespace DigitalTwin.HandVisualizer
{
    /// <summary>
    /// Receives hand joint angles (in degrees) over UDP from HandUDPSender (port 5055)
    /// and drives the rigid-body joint hierarchy of robot-hand-rigged.glb.
    /// </summary>
    public class RobotHandUDPController : MonoBehaviour
    {
        [Header("Network (matches src/process/config/cfg.yaml)")]
        [SerializeField] private int udpPort = 5055;
        [SerializeField] private bool ignoreInvalidFingers = false;

        [Header("Motion & Axis Calibration")]
        [Tooltip("Interpolation speed for joint rotations (0 = instant).")]
        [SerializeField] private float smoothSpeed = 18f;
        [Tooltip("Flip to -1 if long fingers bend backward instead of curling into a fist.")]
        [SerializeField] private float fingerFlexionSign = 1f;
        [SerializeField] private float fingerAbductionSign = 1f;
        [Tooltip("Thumb curls around local Z (-1 curls inward toward palm); CMC flexes around local Y.")]
        [SerializeField] private float thumbFlexionSign = -1f;
        [SerializeField] private float thumbAbductionSign = 1f;
        [Tooltip("Sign for Thumb_CMC pronation around local X (magnitude comes from cfg.yaml via UDP).")]
        [SerializeField] private float thumbPronationSign = 1f;
        [Tooltip("Subtract resting CoR/camera curvature (deg) from long-finger MCP flexion.")]
        [Range(0f, 35f)]
        [SerializeField] private float fingerMcpRestingOffsetDeg = 15f;
        [Tooltip("Subtract resting curvature (deg) from long-finger PIP flexion (keep low so small bends are preserved).")]
        [Range(0f, 30f)]
        [SerializeField] private float fingerPipRestingOffsetDeg = 0f;
        [Tooltip("Subtract resting curvature (deg) from long-finger DIP flexion (keep low so small bends are preserved).")]
        [Range(0f, 30f)]
        [SerializeField] private float fingerDipRestingOffsetDeg = 0f;
        [Tooltip("Resting CMC flexion/opposition angle (deg) of an open hand relative to 2nd metacarpal.")]
        [Range(-30f, 60f)]
        [SerializeField] private float thumbCmcFeRestingOffsetDeg = 25f;
        [Tooltip("Resting CMC radial abduction angle (deg) of an open hand (negative = abducted away from index).")]
        [Range(-70f, 10f)]
        [SerializeField] private float thumbCmcAaRestingOffsetDeg = -30f;
        [Tooltip("Subtract resting curvature (deg) from Thumb MCP/IP flexion so open thumb stays straight.")]
        [Range(0f, 30f)]
        [SerializeField] private float thumbJointRestingOffsetDeg = 8f;
        [Tooltip("Click in Play Mode while holding an open hand to calibrate long-finger and thumb resting offsets.")]
        [SerializeField] private bool calibrateOpenPoseNow = false;
        [Tooltip("Prevent thumb from clipping through curled index/middle fingers by ensuring minimum CMC palmar opposition.")]
        [SerializeField] private bool preventThumbMeshClipping = true;
        [Range(20f, 70f)]
        [SerializeField] private float minThumbFistOppositionDeg = 52f;

        [Header("Test Mode (No Python Required)")]
        [Tooltip("Enable to curl/uncurl all fingers and wrist automatically in Play Mode.")]
        [SerializeField] private bool testSweepMode = false;
        [SerializeField] private float testSweepSpeed = 1.5f;

        [Header("Debug Status (Read Only)")]
        [SerializeField] private bool isReceiving;
        [SerializeField] private double lastTimestamp;

        // Cached joint transforms and their bind-pose local rotations
        private readonly Dictionary<string, Transform> _joints = new Dictionary<string, Transform>();
        private readonly Dictionary<string, Quaternion> _initialRotations = new Dictionary<string, Quaternion>();
        private readonly Dictionary<string, Quaternion> _targetLocalOffsets = new Dictionary<string, Quaternion>();

        private UdpClient _udpClient;
        private Thread _receiveThread;
        private volatile bool _running;

        private readonly object _payloadLock = new object();
        private HandUdpPayload _latestPayload;
        private bool _hasNewPayload;

        private static readonly string[] LongFingers = { "index", "middle", "ring", "pinky" };
        private static readonly string[] LongFingerPrefixes = { "Index", "Middle", "Ring", "Pinky" };

        #region Unity Lifecycle

        private void Awake()
        {
            BindJoints();
        }

        private void OnEnable()
        {
            StartUdpListener();
        }

        private void OnDisable()
        {
            StopUdpListener();
        }

        private void OnApplicationQuit()
        {
            StopUdpListener();
        }

        private void Update()
        {
            if (testSweepMode)
            {
                ApplyTestSweepTargets();
            }
            else
            {
                ConsumeLatestPayload();
            }

            ApplyJointRotations();
        }

        #endregion

        #region Joint Binding & Kinematics

        [ContextMenu("Rebind Hand Joints")]
        public void BindJoints()
        {
            _joints.Clear();
            _initialRotations.Clear();
            _targetLocalOffsets.Clear();

            string[] expectedJointNames =
            {
                "Wrist_Flexion", "Wrist_Deviation",
                "Index_MCP", "Index_PIP", "Index_DIP",
                "Middle_MCP", "Middle_PIP", "Middle_DIP",
                "Ring_MCP", "Ring_PIP", "Ring_DIP",
                "Pinky_MCP", "Pinky_PIP", "Pinky_DIP",
                "Thumb_CMC", "Thumb_MCP", "Thumb_IP"
            };

            var lookup = new Dictionary<string, Transform>(StringComparer.Ordinal);
            foreach (Transform t in GetComponentsInChildren<Transform>(true))
            {
                if (!lookup.ContainsKey(t.name))
                {
                    lookup[t.name] = t;
                }
            }

            int boundCount = 0;
            foreach (string jointName in expectedJointNames)
            {
                if (lookup.TryGetValue(jointName, out Transform jointTransform))
                {
                    _joints[jointName] = jointTransform;
                    _initialRotations[jointName] = jointTransform.localRotation;
                    _targetLocalOffsets[jointName] = Quaternion.identity;
                    boundCount++;
                }
                else
                {
                    Debug.LogWarning($"[RobotHandUDPController] Missing joint node '{jointName}' under '{name}'.");
                }
            }

            Debug.Log($"[RobotHandUDPController] Bound {boundCount}/{expectedJointNames.Length} hand joints.");
        }

        private void ConsumeLatestPayload()
        {
            HandUdpPayload payload = null;
            lock (_payloadLock)
            {
                if (_hasNewPayload)
                {
                    payload = _latestPayload;
                    _hasNewPayload = false;
                }
            }

            if (payload == null || payload.fingers == null)
            {
                return;
            }

            isReceiving = true;
            lastTimestamp = payload.ts;

            // Long fingers: index, middle, ring, pinky
            LongFingerAngles[] fingerData =
            {
                payload.fingers.index,
                payload.fingers.middle,
                payload.fingers.ring,
                payload.fingers.pinky
            };

            ThumbAngles thumb = payload.fingers.thumb;

            if (calibrateOpenPoseNow)
            {
                CalibrateOpenPoseOffsets(fingerData, thumb);
                calibrateOpenPoseNow = false;
            }

            float indexCurlFactor = 0f;
            for (int i = 0; i < LongFingers.Length; i++)
            {
                LongFingerAngles data = fingerData[i];
                if (data == null || (ignoreInvalidFingers && !data.valid))
                {
                    continue;
                }

                string prefix = LongFingerPrefixes[i];
                float mcpFe = Mathf.Max(0f, data.mcp_fe - fingerMcpRestingOffsetDeg);
                float pipFe = Mathf.Max(0f, data.pip_fe - fingerPipRestingOffsetDeg);
                float dipFe = Mathf.Max(0f, data.dip_fe - fingerDipRestingOffsetDeg);

                if (i == 0)
                {
                    indexCurlFactor = Mathf.Clamp01((mcpFe + pipFe - 40f) / 90f);
                }

                SetTargetEuler($"{prefix}_MCP", mcpFe * fingerFlexionSign, 0f, data.mcp_aa * fingerAbductionSign);
                SetTargetEuler($"{prefix}_PIP", pipFe * fingerFlexionSign, 0f, 0f);
                SetTargetEuler($"{prefix}_DIP", dipFe * fingerFlexionSign, 0f, 0f);
            }

            // Thumb
            // In robot-hand-rigged.glb, Thumb_CMC -> Thumb_MCP extends along local -X:
            //   - Rotating around X twists the thumb along its own axis (avoid).
            //   - Rotating around +Y moves -X toward +Z (palmar opposition/flexion).
            //   - Rotating around -Z moves -X toward +Y (adduction toward index); +Z abducts outward.
            // Thumb_MCP and Thumb_IP extend along local +Y:
            //   - Rotating around -Z (thumbFlexionSign = -1) moves +Y toward +X (curls into palm).
            if (thumb != null && (!ignoreInvalidFingers || thumb.valid))
            {
                float cmcFe = Mathf.Clamp(thumb.cmc_fe - thumbCmcFeRestingOffsetDeg, -10f, 65f);
                float cmcAa = Mathf.Clamp(thumb.cmc_aa - thumbCmcAaRestingOffsetDeg, -20f, 50f);
                float mcpFe = Mathf.Clamp(thumb.mcp_fe - thumbJointRestingOffsetDeg, 0f, 80f);
                float ipFe = Mathf.Clamp(thumb.ip_fe - thumbJointRestingOffsetDeg, 0f, 90f);

                if (preventThumbMeshClipping)
                {
                    float thumbCurlFactor = Mathf.Clamp01((mcpFe + ipFe) / 80f);
                    float minOpposition = minThumbFistOppositionDeg * indexCurlFactor * thumbCurlFactor;
                    cmcFe = Mathf.Max(cmcFe, minOpposition);
                }

                SetTargetEuler("Thumb_CMC", thumb.pronation_deg * thumbPronationSign, cmcFe * -thumbFlexionSign, -cmcAa * thumbAbductionSign);
                SetTargetEuler("Thumb_MCP", 0f, 0f, mcpFe * thumbFlexionSign);
                SetTargetEuler("Thumb_IP", 0f, 0f, ipFe * thumbFlexionSign);
            }
        }

        private void CalibrateOpenPoseOffsets(LongFingerAngles[] fingerData, ThumbAngles thumb)
        {
            float mcpSum = 0f;
            float pipSum = 0f;
            float dipSum = 0f;
            int validCount = 0;

            foreach (LongFingerAngles data in fingerData)
            {
                if (data == null || (ignoreInvalidFingers && !data.valid))
                {
                    continue;
                }

                mcpSum += data.mcp_fe;
                pipSum += data.pip_fe;
                dipSum += data.dip_fe;
                validCount++;
            }

            if (validCount > 0)
            {
                fingerMcpRestingOffsetDeg = Mathf.Clamp(mcpSum / validCount, 0f, 35f);
                fingerPipRestingOffsetDeg = Mathf.Clamp(pipSum / validCount, 0f, 30f);
                fingerDipRestingOffsetDeg = Mathf.Clamp(dipSum / validCount, 0f, 30f);
            }

            if (thumb != null && (!ignoreInvalidFingers || thumb.valid))
            {
                thumbCmcFeRestingOffsetDeg = Mathf.Clamp(thumb.cmc_fe, -30f, 60f);
                thumbCmcAaRestingOffsetDeg = Mathf.Clamp(thumb.cmc_aa, -70f, 10f);
                thumbJointRestingOffsetDeg = Mathf.Clamp((thumb.mcp_fe + thumb.ip_fe) * 0.5f, 0f, 30f);
            }
        }

        private void ApplyTestSweepTargets()
        {
            float t = (Mathf.Sin(Time.time * testSweepSpeed) + 1f) * 0.5f; // 0..1
            float wristAngle = Mathf.Sin(Time.time * testSweepSpeed * 0.5f) * 20f;

            SetTargetEuler("Wrist_Flexion", wristAngle * fingerFlexionSign, 0f, 0f);
            SetTargetEuler("Wrist_Deviation", 0f, 0f, wristAngle * 0.5f * fingerAbductionSign);

            foreach (string prefix in LongFingerPrefixes)
            {
                SetTargetEuler($"{prefix}_MCP", Mathf.Lerp(0f, 75f, t) * fingerFlexionSign, 0f, 0f);
                SetTargetEuler($"{prefix}_PIP", Mathf.Lerp(0f, 95f, t) * fingerFlexionSign, 0f, 0f);
                SetTargetEuler($"{prefix}_DIP", Mathf.Lerp(0f, 65f, t) * fingerFlexionSign, 0f, 0f);
            }

            SetTargetEuler("Thumb_CMC", Mathf.Lerp(0f, 45f, t) * thumbPronationSign, Mathf.Lerp(0f, minThumbFistOppositionDeg, t) * -thumbFlexionSign, 0f);
            SetTargetEuler("Thumb_MCP", 0f, 0f, Mathf.Lerp(0f, 35f, t) * thumbFlexionSign);
            SetTargetEuler("Thumb_IP", 0f, 0f, Mathf.Lerp(0f, 50f, t) * thumbFlexionSign);
        }

        private void SetTargetEuler(string jointName, float xDeg, float yDeg, float zDeg)
        {
            if (_targetLocalOffsets.ContainsKey(jointName))
            {
                _targetLocalOffsets[jointName] = Quaternion.Euler(xDeg, yDeg, zDeg);
            }
        }

        private void ApplyJointRotations()
        {
            float lerpFactor = smoothSpeed <= 0f ? 1f : 1f - Mathf.Exp(-smoothSpeed * Time.deltaTime);

            foreach (var kvp in _joints)
            {
                string jointName = kvp.Key;
                Transform joint = kvp.Value;
                if (joint == null)
                {
                    continue;
                }

                Quaternion desired = _initialRotations[jointName] * _targetLocalOffsets[jointName];
                joint.localRotation = lerpFactor >= 1f
                    ? desired
                    : Quaternion.Slerp(joint.localRotation, desired, lerpFactor);
            }
        }

        #endregion

        #region UDP Receiver

        private void StartUdpListener()
        {
            if (_running)
            {
                return;
            }

            try
            {
                _udpClient = new UdpClient(udpPort);
                _running = true;
                _receiveThread = new Thread(ReceiveLoop)
                {
                    IsBackground = true,
                    Name = $"HandUDPListener_{udpPort}"
                };
                _receiveThread.Start();
                Debug.Log($"[RobotHandUDPController] Listening for hand angles on UDP port {udpPort}.");
            }
            catch (Exception ex)
            {
                Debug.LogError($"[RobotHandUDPController] Failed to bind UDP port {udpPort}: {ex.Message}");
            }
        }

        private void StopUdpListener()
        {
            _running = false;

            if (_udpClient != null)
            {
                try { _udpClient.Close(); } catch { /* ignore on shutdown */ }
                _udpClient = null;
            }

            if (_receiveThread != null && _receiveThread.IsAlive)
            {
                _receiveThread.Join(200);
                _receiveThread = null;
            }

            isReceiving = false;
        }

        private void ReceiveLoop()
        {
            IPEndPoint remoteEndPoint = new IPEndPoint(IPAddress.Any, 0);

            while (_running)
            {
                try
                {
                    byte[] data = _udpClient.Receive(ref remoteEndPoint);
                    string json = Encoding.UTF8.GetString(data);
                    HandUdpPayload parsed = JsonUtility.FromJson<HandUdpPayload>(json);

                    if (parsed != null && parsed.fingers != null)
                    {
                        lock (_payloadLock)
                        {
                            _latestPayload = parsed;
                            _hasNewPayload = true;
                        }
                    }
                }
                catch (SocketException)
                {
                    // Expected when UdpClient is closed during shutdown
                    if (!_running) break;
                }
                catch (Exception ex)
                {
                    if (_running)
                    {
                        Debug.LogWarning($"[RobotHandUDPController] UDP parse error: {ex.Message}");
                    }
                }
            }
        }

        #endregion

        #region JSON DTOs (matches HandUDPSender.format_payload)

        [Serializable]
        private class HandUdpPayload
        {
            public double ts;
            public FingersContainer fingers;
        }

        [Serializable]
        private class FingersContainer
        {
            public ThumbAngles thumb;
            public LongFingerAngles index;
            public LongFingerAngles middle;
            public LongFingerAngles ring;
            public LongFingerAngles pinky;
        }

        [Serializable]
        private class ThumbAngles
        {
            public float cmc_fe;
            public float cmc_aa;
            public float mcp_fe;
            public float ip_fe;
            public float pronation_deg;
            public bool valid;
        }

        [Serializable]
        private class LongFingerAngles
        {
            public float mcp_fe;
            public float mcp_aa;
            public float pip_fe;
            public float dip_fe;
            public bool valid;
        }

        #endregion
    }
}
