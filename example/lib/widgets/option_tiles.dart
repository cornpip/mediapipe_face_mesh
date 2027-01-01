import 'package:material_ui/material_ui.dart';

TextStyle _labelStyleOf(BuildContext context) => TextStyle(
  fontSize: 13,
  fontWeight: FontWeight.w600,
  color: Theme.of(context).colorScheme.onSurface,
);

Color _fillOf(BuildContext context) =>
    Theme.of(context).colorScheme.onSurface.withValues(alpha: 0.05);

Color _lineOf(BuildContext context) =>
    Theme.of(context).colorScheme.outlineVariant;

BoxDecoration _tileDecoration(BuildContext context) => BoxDecoration(
  color: _fillOf(context),
  border: Border.all(color: _lineOf(context)),
  borderRadius: BorderRadius.circular(12),
);

/// A collapsible group of option tiles.
class OptionsPanel extends StatelessWidget {
  const OptionsPanel({
    super.key,
    required this.title,
    required this.children,
    this.initiallyExpanded = false,
  });

  final String title;
  final List<Widget> children;
  final bool initiallyExpanded;

  @override
  Widget build(BuildContext context) {
    final RoundedRectangleBorder shape = RoundedRectangleBorder(
      side: BorderSide(color: _lineOf(context)),
      borderRadius: BorderRadius.circular(12),
    );
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
      child: ExpansionTile(
        initiallyExpanded: initiallyExpanded,
        shape: shape,
        collapsedShape: shape,
        backgroundColor: _fillOf(context),
        collapsedBackgroundColor: _fillOf(context),
        tilePadding: const EdgeInsets.symmetric(horizontal: 14),
        // Top room for the floating label of a first dropdown.
        childrenPadding: const EdgeInsets.fromLTRB(10, 8, 10, 10),
        title: Text(title, style: _labelStyleOf(context)),
        children: children,
      ),
    );
  }
}

/// A labeled switch. A null [onChanged] disables it.
class SwitchTile extends StatelessWidget {
  const SwitchTile({
    super.key,
    required this.label,
    required this.value,
    required this.onChanged,
  });

  final String label;
  final bool value;
  final ValueChanged<bool>? onChanged;

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: _tileDecoration(context),
      padding: const EdgeInsets.only(left: 14),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: _labelStyleOf(context),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          Transform.scale(
            scale: 0.78,
            child: Switch(
              value: value,
              onChanged: onChanged,
              materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
            ),
          ),
        ],
      ),
    );
  }
}

/// A label, the current angle, and a rotate-by-90° button. A null
/// [onRotate] disables the button.
class RotationTile extends StatelessWidget {
  const RotationTile({
    super.key,
    required this.label,
    required this.tooltip,
    required this.degrees,
    required this.onRotate,
  });

  final String label;
  final String tooltip;
  final int degrees;
  final VoidCallback? onRotate;

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: _tileDecoration(context),
      padding: const EdgeInsets.only(left: 14, right: 4),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: _labelStyleOf(context),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          Text(
            '$degrees°',
            style: _labelStyleOf(context).copyWith(fontWeight: FontWeight.w400),
          ),
          IconButton(
            icon: const Icon(Icons.rotate_right, size: 20),
            tooltip: tooltip,
            onPressed: onRotate,
          ),
        ],
      ),
    );
  }
}

/// A dropdown styled like the option tiles. A null [onChanged] disables it.
class LabeledDropdown<T> extends StatelessWidget {
  const LabeledDropdown({
    super.key,
    required this.label,
    required this.value,
    required this.items,
    required this.onChanged,
    this.isExpanded = false,
  });

  final String label;
  final T? value;
  final List<DropdownMenuItem<T>> items;
  final ValueChanged<T?>? onChanged;
  final bool isExpanded;

  @override
  Widget build(BuildContext context) {
    OutlineInputBorder border(Color color, [double width = 1]) =>
        OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: BorderSide(color: color, width: width),
        );
    return DropdownButtonFormField<T>(
      // initialValue needs Flutter 3.35; the package supports 3.32.
      // ignore: deprecated_member_use
      value: value,
      isDense: true,
      isExpanded: isExpanded,
      borderRadius: BorderRadius.circular(12),
      style: _labelStyleOf(context),
      icon: const Icon(Icons.expand_more_rounded, size: 20),
      decoration: InputDecoration(
        labelText: label,
        isDense: true,
        filled: true,
        fillColor: _fillOf(context),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 14,
          vertical: 12,
        ),
        labelStyle: TextStyle(
          fontSize: 12,
          color: Theme.of(context).colorScheme.onSurfaceVariant,
        ),
        floatingLabelStyle: const TextStyle(fontSize: 12.5),
        border: border(_lineOf(context)),
        enabledBorder: border(_lineOf(context)),
        focusedBorder: border(Theme.of(context).colorScheme.primary, 1.4),
      ),
      items: items,
      onChanged: onChanged,
    );
  }
}
