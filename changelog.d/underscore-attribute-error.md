### Changed

- A kernel that reads a device-class object's attribute whose name starts with an
  underscore (`self._value`), which kernels do not see, is refused with an error
  that says so and suggests a name.
