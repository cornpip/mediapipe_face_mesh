import 'package:material_ui/material_ui.dart';

/// The demos of the example app. They share one camera and one pipeline, so
/// switching between them only changes what is shown.
enum Demo {
  mesh('Mesh', Icons.grid_4x4, 'Landmarks, detection boxes and tracking'),
  expressions(
    'Expressions',
    Icons.sentiment_satisfied_alt,
    'The 52 blendshape coefficients',
  ),
  measure('Measure', Icons.straighten, 'Head pose and face distances'),
  head(
    '3D Head',
    Icons.face_retouching_natural,
    'A 3D head that follows yours',
  );

  const Demo(this.label, this.icon, this.summary);

  final String label;
  final IconData icon;
  final String summary;
}
