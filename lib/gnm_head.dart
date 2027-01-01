/// GNM, Google's 3D head model, as data: a head with its eyeballs, teeth
/// and tongue, texture coordinates and 68 expressions, in the space of the
/// face mesh.
///
/// Experimental: the API may change in a minor release.
///
/// [GnmHeadRig.average] is the average head, built in. [GnmHeadView] says
/// where it is in the picture, and [GnmHeadRig.shape] moves its face with
/// the blendshapes.
///
/// A person's own head needs two files that are not in the package.
/// [GnmHeadFiles.download] fetches them. Then [GnmHeadScan] says which photos
/// to take, [GnmLandmarker] finds GNM's landmarks in each,
/// [fitGnmHeadInBackground] makes the head and [GnmHeadTracker] finds it in each
/// camera frame. [GnmHeadRig.new] is that head as a mesh.
///
/// [fitGnmTongue] reads the tongue, which the blendshapes leave out, from
/// GNM's landmarks.
///
/// The package does not draw the head. The example's 3D Head demo does,
/// on a canvas.
library;

export 'src/gnm/dense_landmarks.dart'
    show GnmLandmarker, GnmLandmarks, GnmRegion;
export 'src/gnm/frame_image.dart';
export 'src/gnm/expression_map.dart';
export 'src/gnm/head_mesh.dart';
export 'src/gnm/gnm_files.dart'
    show
        GnmHeadDownloadException,
        GnmHeadFileSource,
        GnmHeadFiles,
        GnmHeadSources,
        gnmHeadCacheDirectory;
export 'src/gnm/head_fit.dart'
    show
        GnmHead,
        GnmFitData,
        GnmPhotoLandmarks,
        fitGnmHead,
        fitGnmHeadInBackground;
export 'src/gnm/head_scan.dart';
export 'src/gnm/head_tongue.dart';
export 'src/gnm/head_tracker.dart'
    show GnmHeadPose, GnmHeadTracker, gnmFaceMeshRegion, gnmHeadRegion;
