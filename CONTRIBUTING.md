# Contributing

## No network addresses, machines or people

Never write in the code, tests, docs or commit messages:

- an IP address of a local network (`192.168.…`, `10.…`, `172.16–31.…`);
- a machine's or a share's name (a network path to a named machine, a mount point named after a server);
- a person's e-mail, user name or home folder;
- a client's project or shot names.

This repository is public. A studio's real addresses and paths are read from the
Settings or from an environment variable (given at run time, or when building), never written
in the source. In tests use neutral ones: `\\server\share`, `/mnt/share`, `192.0.2.1`,
`someone@example.com`, `DEMO`, `cam_SHA01`.

The **No network addresses** check runs on every pull request and comments when it finds one.

## Licence of contributions

Gear Comp is under the Apache License 2.0. What you contribute is under the same licence
(its section 5): by opening a pull request you say you have the right to give it so. Do not
paste code from elsewhere without its licence allowing it, and name its origin in the pull
request.
