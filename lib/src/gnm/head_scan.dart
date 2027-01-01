import 'package:meta/meta.dart';

/// One pose the head scan asks for.
@experimental
class GnmHeadScanStep {
  /// Creates a step. The angles are in degrees.
  const GnmHeadScanStep(
    this.name,
    this.instruction, {
    this.yawMin = -8,
    this.yawMax = 8,
    this.pitchMin = -12,
    this.pitchMax = 12,
  });

  /// A short name for the step.
  final String name;

  /// What to tell the person.
  final String instruction;

  /// Smallest accepted yaw, in degrees from the front pose. Positive yaw
  /// is toward the person's left, positive pitch is chin down.
  final double yawMin;

  /// Largest accepted yaw.
  final double yawMax;

  /// Smallest accepted pitch.
  final double pitchMin;

  /// Largest accepted pitch.
  final double pitchMax;
}

/// Walks a person through the poses a head fit needs and says when the
/// current frame is worth keeping.
///
/// The fit solves one head shape from several photos, and photos from
/// different sides are what tell it the depth of the nose, jaw and brow.
/// A photo is taken once the head is in the asked pose and has stayed
/// still for [holdSeconds], so it is not blurred by motion.
@experimental
class GnmHeadScan {
  /// Creates a scan at its first step.
  GnmHeadScan({this.holdSeconds = 0.6});

  /// The poses asked for, in order.
  static const List<GnmHeadScanStep> steps = <GnmHeadScanStep>[
    GnmHeadScanStep('front', 'Look straight at the camera'),
    GnmHeadScanStep(
      'left',
      'Turn your head to your left',
      yawMin: 20,
      yawMax: 40,
    ),
    GnmHeadScanStep(
      'right',
      'Turn your head to your right',
      yawMin: -40,
      yawMax: -20,
    ),
    GnmHeadScanStep(
      'up',
      'Lift your chin a little',
      pitchMin: -25,
      pitchMax: -10,
    ),
    GnmHeadScanStep(
      'down',
      'Lower your chin a little',
      pitchMin: 10,
      pitchMax: 25,
    ),
  ];

  /// Degrees per frame under which the head counts as still.
  static const double _stillDegrees = 2.5;

  /// How long the head must stay still in a pose, in seconds.
  final double holdSeconds;

  int _index = 0;
  double _basePitch = 0;
  double _baseYaw = 0;
  double? _lastPitch;
  double? _lastYaw;
  double? _heldSince;
  bool _inPose = false;

  /// The step being asked for, or null when every photo is taken.
  GnmHeadScanStep? get current => _index < steps.length ? steps[_index] : null;

  /// How many photos are taken.
  int get taken => _index;

  /// Whether every photo is taken.
  bool get isDone => _index >= steps.length;

  /// True while the head is in the asked pose and only needs to stay still.
  bool get inPose => _inPose;

  /// Feeds one tracked frame. Returns the step to take a photo for when
  /// this frame should be kept, and moves on to the next step.
  ///
  /// [pitch] and [yaw] are the head's own angles in degrees, before any
  /// calibration or mirroring. [time] is in seconds.
  GnmHeadScanStep? offer({
    required double pitch,
    required double yaw,
    required double time,
  }) {
    final GnmHeadScanStep? step = current;
    if (step == null) {
      return null;
    }
    final double? lastPitch = _lastPitch;
    final double? lastYaw = _lastYaw;
    _lastPitch = pitch;
    _lastYaw = yaw;

    // The front pose sets the reference: a camera below or beside the face
    // sees a level head as tilted, so later poses are measured from it.
    final bool isFront = _index == 0;
    final double relativeYaw = isFront ? yaw : yaw - _baseYaw;
    final double relativePitch = isFront ? 0 : pitch - _basePitch;
    _inPose =
        relativeYaw >= step.yawMin &&
        relativeYaw <= step.yawMax &&
        relativePitch >= step.pitchMin &&
        relativePitch <= step.pitchMax;
    final bool still =
        lastPitch != null &&
        lastYaw != null &&
        (pitch - lastPitch).abs() <= _stillDegrees &&
        (yaw - lastYaw).abs() <= _stillDegrees;
    if (!_inPose || !still) {
      _heldSince = null;
      return null;
    }
    final double heldSince = _heldSince ??= time;
    if (time - heldSince < holdSeconds) {
      return null;
    }

    if (isFront) {
      _basePitch = pitch;
      _baseYaw = yaw;
    }
    _index++;
    _heldSince = null;
    _inPose = false;
    return step;
  }

  /// Forgets the tracked motion, for when the face was lost.
  void faceLost() {
    _lastPitch = null;
    _lastYaw = null;
    _heldSince = null;
    _inPose = false;
  }
}
