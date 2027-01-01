# Security

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately instead, from
the repository's **Security** tab (**Report a vulnerability**), with:

- the version of Gear Comp (Help > About) and your system;
- what the problem lets someone do;
- the steps, and the file if one is needed, that show it.

We will confirm that we received your report and tell you what we do about it. Please give us
the time to publish a fix before you make the details public.

## What counts

Gear Comp opens files that come from other people and can be driven by other programs. A
report is welcome for anything that lets one of these do more than it should:

- a scene, an image, a clip, a mesh or a LUT that runs code, writes outside its folders or
  stops the program when it is opened;
- an add-on package or a format plugin that is accepted although it was changed after packing;
- the connection that lets an external agent drive the open scene, and the Python script
  host, reached without the user's consent;
- the update from inside the program running an installer that does not come from the
  publisher of the running copy;
- a team session letting someone read or change a scene they were not invited to.

An ordinary bug (a wrong picture, a crash on your own file with nothing more to it) goes in a
normal issue, or through Help > Send a report….
