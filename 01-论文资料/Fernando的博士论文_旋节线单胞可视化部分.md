## **CHAPTER 3**

**OPTIMALLY-TAILED SPINODAL ARCHITECTED MATERIALS FOR MULTISCALE DESIGN AND MANUFACTURING**

## **3.1 Introduction and Background**

The diverse microarchitectures found in biological materials (Figure 3.1) are a result of formation processes and the need to support a range of mechanical and biological functions, such as fluid transport, regrowth and repair, and resistance to varying mechanical demands. The Wolff-Roux law suggests that bone deposition or resorption responds to changes in mechanical demands and demonstrates the role of optimization in natural multiscale materials and structures [51, 52, 53, 54, 55].

Structural optimization offers an attractive strategy to pursue biomimetic-engineered systems with optimized performance. However, the vast range of functionality observed in nature is challenging to fully integrate into an optimization-based engineering design process. Here, we endow a structural optimization approach with spinodal architected materials to mimic several microstructural characteristics observed in nature, directly targeting stiffness and lightweight-ness in design and indirectly promoting other mechanical and biological functions facilitated by spinodal porosity and randomness at the microscale.

Figure 3.1 shows microstructures observed in several biological systems with varying pore size, shape, density, and directional preference, features that can be readily imitated by spinodal architected materials. Spinodal architected materials are obtained by interpreting one phase in a spinodal phase decomposition as a microstructural material. Their unstructured, stochastic, microstructural features contribute to desirable engineering properties (e.g., high mechanical resilience [56], high energy absorption [57], and insensitivity to imperfections [58]) that often exceed those of structured architected materials (e.g.,

truss and plate lattices). Furthermore, the functional approximation of the spinodal phase decomposition in the form of a Gaussian random field [59, 60] provides broad tunability of microscale anisotropy and porosity for significant design freedom [61].

<img src="images/2-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.1: Spinodal architected materials with tunable anisotropy enable biomimicry of mechanical and biological function in engineered systems. Isotropic, cubic, lamellar, and columnar spinodal architected materials [61], which bear similarities to, for example, the microstructures of a sand dollar [62], trabecular bone [63], wood [52], and the horn of a bighorn sheep [53], respectively, are optimally distributed and oriented during topology optimization of mechanical parts. Stiffness and weight are explicitly targeted in design, while other mechanical and biological functions are promoted implicitly through porosity and randomness of the spinodal features (e.g., increased buckling resistance, bone scaffolding for re-growth and repair).

The use of spinodal architected materials allows for a return to the classical multiscale topology optimization formulation proposed in 1988 by Bendsøe and Kikuchi [64]. This formulation incepted the modern field of topology optimization but has had limited practical success due to manufacturing considerations, such as the connectivity of locally oriented microarchitectures. To overcome this limitation, several dehomogenization tech-

niques have been developed to map the oriented microarchitectures onto a smoothly varying field [65, 66, 67]. Alternatively, several variations of multiscale topology optimization have been proposed that avoid the need to orient microarchitectures, such as concurrent approaches that optimize both micro- and macroscale geometries [68, 69]. Spinodal architected materials provide a means to obtain solutions directly from Bendsøe and Kikuchi’s original approach, without the need for expensive dehomogenization procedures, and are particularly suited for the design of three-dimensional (3D) engineered parts with high levels of geometric complexity at multiple scales. However, the integration of spinodal architected materials with topology optimization for the design of such parts and their manufacturing has yet to be demonstrated.

To address these issues, we propose an extended version of Bendsøe and Kikuchi’s original formulation that accommodates multiple candidate spinodal realizations, as well as optimization of their locally varying microscale orientation and density, as illustrated in Figure 3.2. We achieve a sufficiently rich design space by considering one microarchitecture from each of the four anisotropic spinodal classes defined in Figure 3.1. We demonstrate the ability of spinodal embedding in 3D to outperform designs based on standard, density-based topology optimization, which only consider a single, solid, isotropic material. Each candidate spinodal architected material is characterized by a pre-defined restriction of the space of wave vectors defining the underlying Gaussian random field, but porosity and orientation are free to vary. The approach is verified theoretically with a simple cantilever beam in which the selected spinodal microarchitectures align with the principal stress trajectories predicted by Michell in 1904 [70]. We also demonstrate the practical relevance of the approach by designing and prototyping a stiff and lightweight jet-engine bracket and a porous craniofacial implant [71, 72, 73] that not only provides necessary mechanical function but could also be used to promote bone regeneration using biocompatible materials that stimulate cell growth [62, 74, 75]. Finally, the physical relevance of the approach is demonstrated by using a scalable voxel-based method to translate

the optimized, spinodal-encoded parts into manufacturable representations with seamless microscale transitions. We obtain physical realizations using masked stereolithography (m-SLA) 3D printing. This work lead to the publication [76], which was featured on the cover of the Advanced Materials Journal [77].

<img src="images/4-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

**Figure 3.2:** The spinodal topology optimization formulation pursued here consists of selecting a spinodal architected material from a subset of spinodal classes that cover a wide range of the anisotropic material space and choosing their porosity and orientation to promote stiffness and lightweightedness.

## **3.2 Spinodal Architected Material**

Spinodal decomposition [78] occurs when a two-phase system spontaneously separates without nucleation. Systems that allow spinodal-like phase separation exist in a local maximum energy state, and therefore, random fluctuations in the concentration of the two-phases reduce the free energy of the system causing the spontaneous separation. The spin-

odal separation of phases can be modeled by the Cahn–Hilliard equation [79, 80],
$$
\frac{\partial c}{\partial t} = D \nabla^2 \left( c^3 - c - \omega \nabla^2 c \right), \tag{3.1}
$$
where $c$ is the concentration of the two phases, $D$ is a diffusion coefficient, and $\omega$ is related to the transition region between phases. Equation 3.1 is computationally expensive to solve and provides limited control over the spinodal decomposition phase separation; however, the phase field characterizing a spinodal phase decomposition of a homogeneous solution can be approximated by a Gaussian random field of the form,
$$
\phi \left( \mathbf{x} \right) = \sqrt{\frac{2}{N}} \sum_{i=1}^{N} \cos \left( \kappa \mathbf{n}_i \cdot \mathbf{x} + \mu_i \right), \tag{3.2}
$$
as the number of waves, $N$, goes to infinity [59, 60]. Equation 3.2 is a more convenient representation of spinodal phase decomposition than Equation 3.1 and provides freedom to manipulate the form of the associated phase field. Each wave in Equation 3.2 has the same amplitude and wavelength controlled by $N$ and $\kappa$, respectively. The phase shift of wave $i$, $\mu_i \in \mathcal{U} \left[ 0, 2\pi \right)$, is randomly sampled from a uniform distribution. When the number of wave vectors is large, $\phi \left( \mathbf{x} \right)$ is statistically homogeneous. Furthermore, when the wave vectors, $\mathbf{n}_i$, $i = 1, \dots, N$, are randomly sampled from the unit sphere, i.e., $\mathbf{n}_i \in \mathcal{U} \left[ \mathbb{S}^2 \right] \forall i$, $\phi \left( \mathbf{x} \right)$ is statistically isotropic; however, when the space of wave vectors is restricted, $\phi \left( \mathbf{x} \right)$ becomes statistically anisotropic. The phase field, $\phi \left( \mathbf{x} \right)$, is interpreted as a mechanical (spinodal) architected material characterized by the level set function,
$$
\chi \left( \mathbf{x} \right) = \begin{cases} 1 & \text{if } \phi \left( \mathbf{x} \right) \leq \phi_{\text{cut}} \left( \rho \right) \\ 0 & \text{otherwise}, \end{cases} \tag{3.3}
$$
such that one phase of the spinodal phase decomposition is interpreted as a solid material and the other as void. The level set cutoff is defined as $\phi_{\text{cut}} \left( \rho \right) = \sqrt{2} \text{erf}^{-1} \left( 2\rho - 1 \right)$, where $\rho$ controls the density of solid material [60]. In this context, $\kappa$ in Equation 3.2 is interpreted

<img src="images/6-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.3: Effect of spinodal feature size parameter, $\kappa$, and spinodal density, $\rho$, on the spinodal microstructure of the isotropic spinodal class. By varying $\kappa$ we can directly and arbitrarily tune the microstructure length scale, and by varying $\rho$ we can locally control the density of the architected material. Notice that for $\rho = 0.25$ the microstructure starts to become disconnected.

as the spinodal feature size parameter that controls the length scale of the spinodal features.
The influence of the spinodal feature size parameter, $\kappa$, and the spinodal density, $\rho$, are displayed in Figure 3.3 for an isotropic spinodal architected material.

Using a Gaussian random field to generate spinodal microstructures provides several benefits, such as the ability to tune the anisotropy of the candidate spinodal architected materials, align variable-porosity microarchitectures along principal stress trajectories during topology optimization, and manufacture spatially-varying microarchitectures without requiring special treatment at transitions between different spinodal classes, orientations,

or porosities. Additionally, using a Gaussian random field allows for a scalable, multiscale manufacturing framework in which macro and microscale features can be scaled independently and arbitrarily to satisfy requirements on the separation of length scales, manufacturing constraints, or application-specific multiscale features.

### 3.2.1 Spinodal Classes

The associated spinodal architected materials considered here inherit the statistical properties of the phase field function, $\phi(\mathbf{x})$, and thus, by restricting the space of wave vectors, anisotropic mechanical properties of the spinodal architected material can be tuned [81, 61]. To define the four spinodal architected material classes considered, the space of wave vectors is restricted such that,

$$
\mathbf{n}_i \in \mathcal{U} \left[ \{\mathbf{m} \in \mathbb{S}^2 : (|\mathbf{m} \cdot \mathbf{e}_1| > \cos \theta_1) \oplus (|\mathbf{m} \cdot \mathbf{e}_2| > \cos \theta_2) \oplus (|\mathbf{m} \cdot \mathbf{e}_3| > \cos \theta_3)\} \right],
\tag{3.4}
$$

where $\mathbf{e}_1, \mathbf{e}_2,$ and $\mathbf{e}_3$ form the Cartesian basis of $\mathbb{R}^3$ and $\theta_1, \theta_2, \theta_3 \in [0, \pi/2]$ are cone angles [61]. The specific choice of isotropic, cubic, lamellar, and columnar spinodal architected materials used as candidates in topology optimization are defined by the following cone angles (refer to Figure 3.4):

1. for isotropic, there is no restriction;
2. for cubic, $\theta_1 = \theta_2 = \theta_3 = 30^\circ$;
3. for lamellar, $\theta_1 = 30^\circ, \theta_2 = \theta_3 = 0^\circ$;
4. for columnar, $\theta_1 = \theta_2 = 30^\circ, \theta_3 = 0^\circ$.

Figure 3.4a shows the four particular distributions of the wave vectors (restricted according to cone angles, $\theta_1, \theta_2, \theta_3$, as highlighted in colored patches on the unit sphere).

Note that to avoid sparse connections between the lamella of the lamellar spinodal microarchitectures, we restrict only 85\% of the wave vectors to the cones defined above, and allow 15\% to fall anywhere on the unit sphere.

Figure 3.4b illustrates how the mechanical properties of these spinodal architected materials vary with spinodal density, $\rho$, (i.e., the solid volume fraction of the spinodal microarchitecture) via components of the associated stiffness elasticity tensor, $\mathbf{D}^H$, where the superscript, $H$, indicates that the mechanical properties are determined using computational homogenization [82]. As illustrated by the directional variation of their tensile modulus in Figure 3.4c, the isotropic class has equal stiffness in all directions, the cubic class has high stiffness along the three coordinate axes, the lamellar class has high stiffness in a single plane, and the columnar class has high stiffness along a single axis. Smaller cone angles increase directional bias of the spinodal architected materials and potentially allow for more efficient material use at the microscale, but also limit manufacturability (especially for the lamellar case) by reducing the connectivity of the spinodal microscale features. Nevertheless, with the freedom to arbitrarily orient them and tune their porosity, these four choices of spinodal architected materials cover a wide range of the anisotropic microstructural-material space and facilitate spinodal topology optimization for increased optimality in multiscale, biomimetic structures.

### **3.2.2 Mechanical properties of candidate spinodal architected materials**

Mechanical properties of the spinodal architected materials are obtained using an educational Matlab implementation [83] of computational homogenization [82] that outputs the homogenized stiffness elasticity tensor (in matrix notation) for a representative volume element of a given microstructural-material. The computational homogenization is performed considering the spinodal phase field (with $\kappa = 100$) and associated level set function defined on a unit cube, which is discretized into a $100 \times 100 \times 100$ hexahedral (hex) finite element mesh. Due to statistical homogeneity, any region of the spinodal field behaves

<img src="images/9-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.4: Definition of the isotropic, cubic, lamellar, and columnar candidate spinodal architected materials. **a** Restricted space of wave vectors, $\mathbf{n}_i$, defined by cone angles, $\theta_1$, $\theta_2$, $\theta_3$. Regions indicated by color are those on the surface of the unit sphere where the wave vectors defining a given spinodal architected material can fall. **b** Components of the homogenized stiffness elasticity matrix, $\mathbf{D}^H$, as a function of spinodal density, $\rho$, in the manufacturable range. The data points for $\rho = 0.3, 0.4, 0.5, 0.6, 0.7$ are mean values obtained from the results of computational homogenization on fifteen realizations of each spinodal architected material. The curve fits are based on fourth-order polynomials. **c** Idealized representation of each spinodal microarchitecture for $\rho = 0.3$ and $\rho = 0.7$ and associated elastic surfaces indicating the directional dependence of the tensile modulus.

statistically the same as any other region [81]. As a result, it has been shown for isotropic spinodal architected materials that computational homogenization leads to almost identical mechanical properties for periodic and non-periodic realizations when $N$ is large [60]. For practical reasons, the number of wave vectors used to approximate the spinodal phase field is limited here to a finite value, $N = 1000$, which limits the statistical homogeneity of the phase field. Thus, the homogenized mechanical properties for each class of spinodal architected materials are taken as the average of those obtained from 15 realizations of the phase field. The average and maximum relative standard deviation of these samples is 0.04 and 0.15, respectively. The low standard deviation shows the robustness of the spinodal mechanical properties and provides evidence that, given the sufficient separation of scale, the spinodal mechanical properties are independent of the realization and are not negatively affected by the randomness of the spinodal features.

**3.2.3 Transition Between Spinodal Architected Material Classes and Densities**

To illustrate the seamless transition between spinodal architected material classes and densities, we present, in Figure 3.5, a spinodal tiling that shows patches of phase fields associated with four different spinodal architected materials. Each patch represents one of the four materials, and the interpolated phase field from Equation 3.33 is used to create a single, connected field. The level set function in Equation 3.32 is defined from the interpolated phase field with a linearly-varying spinodal density, ranging from 0.3 to 0.7, as depicted in Figure 3.5a.

We set the bounds on spinodal density, $\underline{\rho} = 0.3$ and $\overline{\rho} = 0.7$, to ensure that the microstructure remains bicontinuous. This is important as isolated solids at low spinodal densities and enclosed voids at high spinodal densities can hinder manufacturability [84, 60]. Figure 3.5a and b show a numerical and a physical (manufactured) representation of the spinodal tiling, respectively. The transitions between the different spinodal architected materials are imperceptible in the manufactured part. Note that, the spinodal architected

<img src="images/11-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.5: Tiling of the four spinodal architected materials illustrating seamless transitions between them. **a** Numerical idealization of and **b** physical (manufactured) spinodal microstructures with undetectable transitions. The physical model in **b** has the exact geometrical features as those shown in the numerical idealization in **a**.

materials are subject to randomness introduced by the underlying Gaussian random field, and Figure 3.5 only illustrates one specific realization.



## **3.4 Manufacturing**

All physical models were fabricated using the Original Prusa SL1 masked-stereolithography 3D printer (Prusa Research, Czech Republic), which shines UV light onto the underside of a resin vat, masked by a $2560 \times 1440$ pixel liquid crystal display (LCD) according to pixellated images (slices), to cure the part layer-by-layer. The pixel edge length is $50.0\,\mu\text{m}$ and we print with a $50.0\,\mu\text{m}$ layer height. The build volume is $120.96 \times 68.04 \times 150\,\text{mm}$. All models are built using Prusa’s Grey Tough acrylate-based photopolymer resin with 8.5 seconds of exposure time per layer. Slicing and spinodal embedding are done with an in-house Matlab code described below and the generated black-and-white png images for each layer are provided to the 3D printer. No support was needed for the cantilever structures; thus, the slices from the Matlab code were sent directly to the 3D printer. For the GE bracket and craniofacial implant, the pixel data were converted to a surface representation (STL) file and imported into PrusaSlicer for support generation. These STL files were at the slicing software’s file size upper limit; thus, a means to generate supports directly in the pixel representation will be desirable for larger-scale parts. Supports were only generated to support the macroscale features. Unsupported bridging features at the microscale had a length scale well below the bridging capabilities of the m-SLA 3D printer.

Our homogenization-based approach enables us to perform topology optimization on a much coarser mesh than is required to define the spinodal features with sufficient detail

and separation of scales. The minimum length scale of the spinodal features is dictated by the resolution of the 3D printer's pixel grid, which can be much finer than the mesh used for topology optimization.

### 3.4.1 Processing optimized spinodal-embedded parts for additive manufacturing

The phase field representation of spinodal architected materials facilitates voxel-based communication of the spinodal-embedded topology optimized parts to a 3D printer. The build volume of the m-SLA 3D printer used here can be thought of as a 3D matrix of pixels (pixel grid). During printing, each pixel is filled with material or no material based on a binary pixelated image projected to the underside of the resin vat for each layer of the part. The coordinates of each pixel can be fed to the phase field function of each spinodal architected material to determine whether it should be assigned solid or void for that spinodal architected material.

The topology optimization fields, $\tilde{\mathbf{Y}}$, $\rho$, $\alpha$, $\beta$, and $\gamma$, defining the existence, porosity, and orientation of the spinodal architected materials, live on a coarser mesh than that of the spinodal features. To determine which spinodal architected material should exist in each pixel of the printer's build volume, $\tilde{\mathbf{Y}}$ is first projected to the printer's fine pixel grid and smoothed to remove artifacts of the coarse topology optimization mesh. Note that due to the multi-material interpolation function, SIMP penalization, and Heaviside projection used during optimization, $\tilde{\mathbf{Y}}$ is close to binary; however, some intermediate values and mixing may remain. After projecting $\tilde{\mathbf{Y}}$ to the pixel grid, sets, $\mathcal{M}_i, i = 1, \dots, m$, are defined to contain pixels in which spinodal architected material $i$ dominates (i.e., pixel $\ell \in \mathcal{M}_i \iff \tilde{y}_{\ell i} = \max_{j=1..m} (\tilde{y}_{\ell j})$). Additionally, to avoid evaluating the spinodal phase fields for pixels that are outside of the macrostructure part, $\mathcal{P}$ is defined as the set of pixels falling within the macrostructure part boundary. Then, for each of the four spinodal architected material considered here, a discrete version of the spinodal phase field,

$$
\phi_{\ell i}^{0}\left(\mathbf{x}_{\ell}\right)=\sqrt{\frac{2}{N}} \sum_{k=1}^{N} \cos \left(\kappa\left[\mathbf{R}\left(\tilde{\alpha}_{\ell}, \tilde{\beta}_{\ell}, \tilde{\gamma}_{\ell}\right) \mathbf{n}_{k i}\right] \cdot \mathbf{x}_{\ell}+\mu_{k}\right),
$$

is defined for $i=1, \ldots, m$ and for all $\ell \in \mathcal{P} \cup \mathcal{M}_{i}$, where $\mathbf{x}_{\ell}$ is the centroidal coordinate of pixel $\ell$. The set of $k=1, \ldots, N$ wave vectors, $\mathbf{n}_{k i}$, precomputed for spinodal architected material $i$ according to the appropriate $\theta_{1}, \theta_{2}, \theta_{3}$ restrictions, is rotated according to the values of $\tilde{\alpha}_{\ell}, \tilde{\beta}_{\ell}$, and $\tilde{\gamma}_{\ell}$, which are projected to the fine pixel grid (without any smoothing) from the orientation design variables defined on the coarse topology optimization mesh. The spinodal feature size parameter, $\kappa$, controls the feature size of the printed spinodal architected materials and is chosen according to the printer's resolution and the size of the macrostructure.

The discrete phase field in Equation 3.32 defines a different spinodal architected material class and a different frame rotation for each pixel, which does not ensure that the spatially-varying spinodal architected material will be well-connected from one pixel to the next. Connectivity is enforced by interpolating the phase fields associated with each spinodal architected material according to

$$
\phi_{\ell}\left(\mathbf{x}_{\ell}\right)=\frac{\sum_{i=1}^{m} \max \left[0,\left(1-d_{H}\left(\mathbf{x}_{\ell}, \mathcal{M}_{i}\right) / R_{\phi}\right)\right]^{1 / 2} \phi_{\ell i}^{0}\left(\mathbf{x}_{\ell}, \tilde{\alpha}_{\ell}, \tilde{\beta}_{\ell}, \tilde{\gamma}_{\ell}\right)}{\sum_{i=1}^{m} \max \left[0,\left(1-d_{H}\left(\mathbf{x}_{\ell}, \mathcal{M}_{i}\right) / R_{\phi}\right)\right]^{1 / 2}},
$$

where $d_{H}$ is the Hausdorff distance, $R_{\phi}$ is the radius of the interpolated phase field, and the $1/2$ exponent is a penalization. A graphical representation of Equation 3.33 is provided in Figure 3.7 to elucidate the spinodal phase field interpolation that leads to smooth transition between them. Then, a discrete version of the level set function,

$$
\chi_{\ell}\left(\mathbf{x}_{\ell}\right)=\left\{\begin{array}{ll}
1 & \text { if } \phi_{\ell}\left(\mathbf{x}_{\ell}\right) \geq \phi_{\mathrm{cut}}\left(\tilde{\rho}_{\ell}\right) \\
0 & \text { otherwise, }
\end{array}\right.
$$

is used to define the final solid-void assignment of each pixel, $\ell \in \mathcal{P}$, where $\tilde{\rho}_{\ell}$ is projected

<img src="images/26-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.7: Graphical representation of the spinodal interpolation process described by Equation 3.33. **a** Two adjacent regions assigned lamellar and columnar spinodal architected materials with a discrete interface between them. **b** Lamellar and columnar spinodal microarchitectures generated via the phase fields represented by the term, $\phi_{\ell i}^{0}\left(\mathbf{x}_{\ell}, \tilde{\alpha}_{\ell}, \tilde{\beta}_{\ell}, \tilde{\gamma}_{\ell}\right)$, of Equation 3.33. **c** Interpolating term, $\max \left[0,\left(1-d_{H}\left(\mathbf{x}_{\ell}, \mathcal{M}_{i}\right) / R_{\phi}\right)\right]^{1/2}$, of Equation 3.33. **d** Interpretation of the lamellar and columnar spinodal microarchitectures associated with the phase fields obtained by multiplying the previous two terms. **e** Final, spatially-varying spinodal microarchitecture obtained by adding the two resulting phase fields to achieve a smooth transition between the lamellar and columnar spinodal architected materials.

from the coarse topology optimization mesh to the fine pixel grid (without any smoothing). Finally, two-dimensional (2D), binary, pixelated images corresponding to each layer of the spinodal-embedded topology-optimized part are obtained directly from the discrete level set field and sent to the 3D printer. A flowchart of the entire process from optimization-based design to additive manufacturing is provided in Figure 3.8.

The proposed voxel-based strategy will open opportunities in manufacturing spinodal-embedded structures using other materials, such as metals and composites, which have a broader range of properties (e.g., stiffness, heat conductivity) and applications (e.g., mechanical components, biomedical implants). The proposed approach is general and extendable but will need to be tailored for each manufacturing platform. For example, with the m-SLA approach considered here, spinodal density limits were set based on limits on the bicontinuous nature of the solid and void phases and pore size limits were controlled by the printer resolution. In other systems, like laser powder bed fusion for metal parts, powder removal and desired geometric accuracy may require different limits on spinodal density

<img src="images/27-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.8: Flowchart of the entire process from defining the design space and performing topology optimization to translating the data to a format the 3D printer can handle and manufacture the part. The cantilever in the background shows the progression (from top to bottom) of the spinodal representation during design, after projection, and after manufacturing.

and/or pore size. Additionally, the layer-wise pixel representation will need to be converted
to a layer-wise scanpath. For only moderate scaling relative to the spinodal-embedded parts
printed here, STL files become prohibitive and the toolpath will likely need to be generated
directly from the pixel data.

### 3.4.2 Spinodal parameters for manufacturing

To improve computational speed, the number of wave vectors is reduced to $N = 100$ when generating the physical phase field from the topology optimization results using Equation 3.32. The wavelength parameter, $\kappa$, used to control the length scale of the spinodal microarchitectures relative to the size of the macrostructure is different for each printed model. The cantilever beams are printed with the largest dimension of the macroscale at 14.4 cm and $\kappa = 6 \text{ cm}^{-1}$. The GE bracket and the craniofacial implant are printed with largest dimension of the macroscale at 17.9 cm and 8.1 cm, respectively, and $\kappa = 4 \text{ cm}^{-1}$. The radius of the interpolated phase field in Equation 3.33 is $R_{\phi} = 0.2 \text{ cm}$ for all problems.

## **3.5 Numerical Results**

### 3.5.1 Spinodal Architecture in the Design of Cantilever Beams

In this section, we explore the use of spinodal topology optimization formulation in the design of a cantilever beam with design domain and boundary conditions as shown in Figure 3.9a. The spinodal class, density, and orientation distribution are simultaneously optimized along with the macroscale geometry, with a total material volume limited to $\bar{v} = 0.05$ of the domain volume (see Equation 3.5). The spinodal architecture is defined by selecting a class, orientation, and porosity at each point in the design domain from the candidate spinodal materials shown in Figure 3.4. The orientation is free to vary arbitrarily in 3D space, and the spinodal density is limited to $\rho = 0.3$ in Figure 3.9a-c and $0.3 \le \rho \le 0.7$ in Figure 3.9d-f. The filter exponent and radius are $q = 1$ and $R = 0.4$ cm, respectively, and the problem is solved on half of the domain (symmetry enforced at the centerline of

the beam, parallel to the $x_1 - x_3$ plane) on a hex mesh with 324,000 elements. The compliance objective function values of the spinodal solutions ($f$) are compared with the standard topology optimization solution ($f_0$), considering a single, solid, isotropic material. The standard (solid) solution and associated $f_0$ are provided in Figure 3.13. The ratio of the compliance objective function values of the spinodal solution to the standard topology optimization solution is represented by $f/f_0$. When the density of the spinodal is limited to $\rho = 0.3$, a shell-like solution is obtained as shown in Figure 3.9a. On the other hand, when the spinodal density is allowed to vary freely within the manufacturable range $0.3 \le \rho \le 0.7$, higher densities are preferred, and the truss-like solution shown in Figure 3.9d is needed to meet the minimum length scale established by the density filter utilized in topology optimization (refer to Equation (3.6)). The spinodal solutions approximate Michell’s solutions, where the material aligns optimally along principal stress trajectories, within the constraints of the topology optimization formulation (e.g., prescribed spinodal microscale topologies, macrostructure minimum length scale, spinodal density bounds). It is important to note that both spinodal solutions only select the columnar spinodal microarchitecture and align the stiff axis of the material along the principal stress trajectories of the macrostructure, as indicated by the streamlines in Figure 3.9b and e. The streamlines are instantaneously tangent to the locally oriented $x_3$ axis of the columnar elastic surface (refer to the coordinate frame in Figure 3.4). By aligning the columnar axis of high stiffness with the principal stress trajectories, a shear-free stress state is obtained in regions of the beam where shear is typically expected. In the truss-like solution, the stiff axis of the columnar spinodal architected material is locally oriented along the axes of the truss members to efficiently take the expected tension and compression. The truss-like solution outperforms the standard solid solution when there is more freedom in the spinodal density, as indicated by $f/f_0 < 1$. This result highlights the advantages of spatially varying spinodal architected materials over widely-used lattice microarchitec-

<img src="images/30-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.9: Optimized spinodal cantilever beams. **a** Design domain, boundary conditions, and numerical solution for the cantilever beam with spinodal density limited to $\rho = 0.3$. Streamlines indicating the orientation of columnar spinodal microarchitecture’s stiff axis and the manufactured part are provided in **b** and **c**, respectively, for the $\rho = 0.3$ solution. **d** Numerical solution for cantilever beam with spinodal density limited to $0.3 \le \rho \le 0.7$. Streamlines indicating the orientation of columnar spinodal microarchitecture’s stiff axis and the manufactured part are provided in **e** and **f**, respectively, for the $0.3 \le \rho \le 0.7$ solution. The objective function value of the standard (solid) solution is $f_0$ and $f/f_0 > 1$ indicates that the $\rho = 0.3$ spinodal solution is inferior to the standard (solid) solution and $f/f_0 < 1$ indicates that the $0.3 \le \rho \le 0.7$ spinodal solution outperforms the standard (solid) solution. Dimensions of the manufactured part agree with those indicated in **a**.

tures. Due to the limited tunability of anisotropic properties and difficulty in guaranteeing connectivity for oriented lattices, lattice-embedded parts tend to have degraded mechanical performance relative to the standard solid solution [85]. Figure 3.14a shows that over $60\%$ of the solution with $f/f_0 < 1$ contains spinodal density in the range $0.65 \le \rho \le 0.7$, while just under $20\%$ contains spinodal density in the range $0.3 \le \rho \le 0.35$. The objective function value of the shell-like solution is sacrificed in pursuit of high porosity, resulting in worse performance than that of the standard (solid) solution (i.e., $f/f_0 > 1$). Nevertheless, higher porosity may be of interest to satisfy design requirements not explicitly integrated into the topology optimization statement (e.g., biological function, buckling resistance). Additionally, it is worth noting that the spinodal-embedded truss members may be more adept at resisting load and geometry uncertainties due to the stochastic nature of spinodal microarchitectures, although this was not explicitly enforced in the design. Figure 3.9c and f show the manufactured shell-like and truss-like solutions, respectively. Each manufactured beam has a length of $14.4$ cm, and close-up views of the embedded spinodal microarchitectures illustrate agreement between the streamlines and local material alignment.

### **3.5.2** Optimal design and spinodal embedding of GE jet engine bracket

The spinodal architected materials defined in Figure 3.4 are also considered in the design of a jet engine bracket from General Electric (GE) in pursuit of a lightweight part [96]. The design domain and boundary conditions are illustrated in Figure 3.10a, with two load cases considered and the objective function, $f$, taken as the sum of compliance associated with each load case. Spinodal density is allowed to vary in the full manufacturable range, $0.3 \le \rho \le 0.7$, and the total material volume of the structure is limited to $\bar{v} = 0.075$ of the domain volume. The filter exponent and radius are $q = 1$ and $R = 0.4$ cm, respectively, and the problem is solved on a hex mesh with 464, 280 elements generated inside a triangulated surface (STL) obtained from a STEP file of GE’s jet engine bracket [96].

<img src="images/32-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.10: Optimized spinodal GE jet engine bracket. **a** Design domain and boundary conditions. **b** Numerical solution with idealized spinodal architected materials embedded. **c** Spinodal-embedded manufactured part. The value $f/f_0 < 1$ indicates that the spinodal solution outperforms the standard solid solution. Dimensions of the manufactured part agree with those indicated in **a**.

Figure 3.10b shows that more than one spinodal architected material was selected during optimization due to the complexity of the design domain and loading conditions. The columnar spinodal microarchitecture tends to locally align its stiff axis along the truss-like legs of the structure, but the lamellar and isotropic spinodal microarchitecture are also used in regions that may be subjected to loading in multiple directions. The constitutive behavior of the isotropic and cubic spinodal architected materials in Figure 3.4b explains why the cubic spinodal architected material is not used anywhere in the part. The cubic spinodal architected material has slightly higher stiffness than the isotropic in directions aligned with the coordinate axes but is less stiff in all other directions. Thus, isotropic is preferred over cubic if multiple, non-orthogonal components of loading are present at a design point.

Figure 3.14 shows the variation of spinodal density for the GE bracket design. Spinodal densities near the bounds are preferred, but slightly more intermediate values are used compared to the cantilever problem. The freedom in spinodal density leads the spinodal solution to outperform the standard (solid) solution as indicated by $f/f_0 < 1$. The standard (solid) solution, considering a single, solid, isotropic material, and the associated $f_0$ are provided in Figure 3.13.

The manufactured GE bracket, shown in Figure 3.10c, has dimensions consistent with those indicated in Figure 3.10a. The well-connected interface between the lamellar and columnar spinodal microarchitectures and the agreement between the expected and manufactured spinodal features are shown in the insets of Figure 3.10b and c. Due to dimensional limitations of the 3D printer, the spinodal-embedded GE bracket was printed in two parts and assembled. Decomposition of the part was facilitated by the functional representation of the spinodal features. The proposed approach enables us to increase the number of pixels in the pixel grid, decode the spinodal features onto it, and then divide the pixel grid into subsets that coincide with our 3D printer’s capabilities.

Topology optimization has been used to design patient-specific craniofacial implants for those suffering from traumatic facial injuries [71, 72]. Previous work in topology optimization focused on obtaining the shape needed to fill the space and support mechanical loads (e.g., masticatory forces), but did not attempt to provide the porosity needed to promote bone regeneration. On the other hand, spinodal microarchitectures have been found more capable of promoting bone re-growth than other architected materials [75]. Here, a craniofacial implant is designed using spinodal topology optimization considering the four spinodal architected materials shown in Figure 3.4 such that both mechanical demands and porosity are targeted in design. The design domain shown in Figure 3.11a was provided by Dr. Tomás Zegard and corresponds to the dimensions of his own face [73]. The total material volume is limited to $\bar{v} = 0.05$ of the domain volume. The filter exponent and radius are $q=1$ and $R=0.3 \text{ cm}$, respectively, and the problem is solved on a hex mesh with 395,720 elements.

Several researchers have found that bone formation is promoted when the scaffold porosity and pore size are 50-90% and 100-400 $\mu$m, respectively [97, 98]. Porosity can be controlled directly in the topology optimization formulation by setting the spinodal density bounds. Pore size can be controlled during manufacturing by selecting the wavelength parameter of the Gaussian random field, $\kappa$ (see Equation 3.2, Equation 3.32, and Figure 3.3). In Figure 3.11b, solutions considering two different sets of spinodal density bounds are compared. The numerical solutions and additional details of the manufactured parts are provided in Figure 3.11c and d. The solution in Figure 3.11c aims for the highest achievable porosity of around 70% by setting the spinodal density to the smallest value that ensures a well-connected microarchitecture ($\rho=0.3$). This solution has the desired porosity, but performs worse than the standard (solid) solution as indicated by $f/f_0 > 1$ (see standard (solid) solution in Figure 3.13). The solution in Figure 3.11d with spinodal density, $0.3 \le \rho \le 0.7$, leads to a design with better mechanical performance ($f/f_0 < 1$),

<img src="images/35-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.11: Optimized spinodal craniofacial implants. **a** Design domain and boundary conditions. **b** Comparison of solutions with spinodal density limited to $\rho = 0.3$ and $0.3 \le \rho \le 0.7$ on the left and right, respectively. The numerical solution with idealized spinodal architected materials embedded and spinodal-embedded manufactured part are provided in **c** and **d** for the $\rho = 0.3$ and $0.3 \le \rho \le 0.7$ solutions, respectively. Dimensions of the manufactured parts agree with those indicated in **a**, which are based on measurements of Dr. Tomás Zegard’s face [73].

but the average porosity is 40%, which is outside of the desired range (see spinodal density variation in Figure 3.14). Both solutions make use of only the columnar and lamellar spinodal microarchitectures, and although they contain the same volume of the bulk material, the increased porosity in the $\rho = 0.3$ solution leads to a bulkier design than that of the $0.3 \le \rho \le 0.7$ solution. The desired scaffold pore size (100-400 $\mu$m) is close to the achievable resolution of the 3D printer. For demonstration purposes, the pores are printed at more than twice the desired size by choosing $\kappa = 4$ cm$^{-1}$, but this value can be tuned depending on the manufacturing platform and the specific application.

Although only designed for stiffness and weight, the spinodal-embedded craniofacial implants could be explored with biocompatible materials for use as prosthetics or bone scaffolds that also promote regeneration and repair. The ability to carefully control porosity and pore size by tuning parameters of the spinodal phase field and/or the optimization problem serves to expand the application space and enhance customization capabilities.

### **3.5.4** Additional details of the design examples

In this section, algorithmic parameters and mesh information are provided for the three design examples. In addition, we provide the standard (solid) topology optimization solutions (i.e., considering a single, solid, isotropic candidate material) and their objective function values, $f_0$, used to evaluate the relative performance of the spinodal designs. Lastly, we include some additional discussion about the spinodal density distribution resulting from spinodal topology optimization.

### Topology optimization algorithmic parameters

To control the magnitude of change in the design variables over the optimization iterations, we consider a move limit, $mv = 0.05$, for the spinodal selection and density design variables, $\mathbf{Z}$ and $\rho$; and a move limit, $mv = 0.25$ radians, for the orientation design variables $\alpha$, $\beta$, and $\gamma$. To avoid undesirable local optima we perform five continuation steps on the

material interpolation parameters: $p = [1, 1.5, 2, 2.5, 3]$ and $\tilde{\gamma} = [0, 0.2, 0.5, 0.8, 1]$. Each continuation step is said to converge after reaching the maximum number of iterations, MaxIter $= [150, 100, 100, 50, 50]$, or the convergence tolerance, tol $= 0.02$ (where convergence is based on the change in the spinodal selection design variables from one iteration to the next). Once continuation on $p$ and $\gamma$ is completed, the $\xi$ parameter that controls the sharpness of the Heaviside approximation (initially set to $\xi = 0.1$) is increased by 0.5 every 15 iterations until it reaches a maximum value of 25. The Heaviside threshold parameter, $\eta = 0.5$, throughout the whole optimization process. In each problem, the initial guess is specified such that the volume constraint is satisfied and each spinodal architected material has an equal volume (i.e., $z_{\ell i} = \overline{v}/\rho_\ell \; \forall \ell, i$ with $\rho_\ell = (\underline{\rho} + \overline{\rho})/2 \; \forall \ell$). At initialization, $\alpha = \beta = \gamma = 0$. To handle the low-density regions we impose an Ersatz stiffness in the void elements equal to $10^{-4}$.

### *Computational Implementation*

In this section, we provide the details of the computational code used to generate the structural optimization results displayed in the section 3.5. All problems were run using a Python 3.6.9 implementation on a machine with 24 Intel Xeon CPUs, 251 GB of RAM, and NVIDIA Titan Xp GPUs with 12 GB of RAM. The Python code requires the $\texttt{numpy}$, $\texttt{sklearn}$, and $\texttt{scipy}$ libraries for the numerical computations, $\texttt{cupy}$ and $\texttt{cupyx}$ libraries for the GPU computations, $\texttt{argparse}$ library for parsing the inputs, and the $\texttt{os}$ library for handling directories and system variables. The code is divided into 5 files: *   $\texttt{main.py}$: Contains the main function and processes the inputs. *   $\texttt{fem\_class.py}$: Contains the $\texttt{fem\_class}$ class responsible for reading and storing the mesh, and the functions for the solution of the finite element method. *   $\texttt{opt\_class.py}$: Contains the $\texttt{opt\_class}$ class responsible for storing and initializing the optimization meta-parameters, variables, and the functions for the opti-

mization algorithm.

*   TO\_spinodal.py: Contains the TO\_spinodal function responsible for the structural optimization.
*   auxiliary\_functions.py: Contains auxiliary functions for the structural optimization, such as the functions for the computation of the objective and constraint functions and their sensitivities.

The main function takes four inputs: the first input (a string) is the location of the file containing the mesh and boundary conditions for the finite element analysis in the neutral file format (https://web.tecgraf.puc-rio.br/neutralfile/), the second input (a string) is the desired location to write the output files, the third input (a float value between 0.0 and 1.0) is the target weight fraction used in the constraint, and the fourth input (a float) is the filter radius. The output file is in the Matlab data format (.mat), and contains the design variables, in this case, the material class, the orientation angles, and the spinodal density variables. The code and file structure are displayed at a high level in Figure 3.12. The pseudo-code in Algorithm 1 provides a more granular description of the computational procedures executed to obtain the optimized structures. The Python code can be found at https://github.com/fsenhora/Spinodal-TO.

*Standard topology optimization solutions*

Designs considering standard topology optimization with a single, solid, isotropic material are provided in **Figure 3.13** for each of the three design problems considered in this work. These designs are based on the same algorithmic parameters and volume fraction limits considered for the spinodal problems reported in this work (i.e., $\overline{v} = 0.05$ for the cantilever and the craniofacial implant; $\overline{v} = 0.075$ for the GE jet engine bracket).

$$
\begin{aligned} 
\hline 
&\textbf{Algorithm 1 Multi-scale Spinodal Topology Optimization pseudo-code} \\[5pt] 
\hline \\[-10pt] 
1: &\ \textbf{procedure } \text{SPINODAL\_TO}(\text{Volume\_Fraction}, \text{Input\_FEM\_file}, \text{Output\_folder}) \\ 
2: &\quad \text{Read Input\_FEM\_file and initialize FEM variables} \\ 
3: &\quad \text{Initialize optimization variables} \\ 
4: &\quad \textbf{while } \text{penalization terms } p, \gamma \text{ and } \xi \text{ need update } \textbf{do} \\ 
5: &\quad \quad \text{Update } p, \gamma \text{ and } \xi \\ 
6: &\quad \quad \textbf{for } \text{Iter} = 1 \cdots \text{MaxIter } \textbf{do} \\ 
7: &\quad \quad \quad \textbf{function } \text{OBJECTIVE FUNCTION}(\mathbf{Z}, \boldsymbol{\rho}, \boldsymbol{\alpha}, \boldsymbol{\beta}, \boldsymbol{\gamma}) \\ 
8: &\quad \quad \quad \quad \text{Compute the material interpolation function using the spinodal class variable } \mathbf{Z} \text{ to obtain the local stiffness} \\ 
9: &\quad \quad \quad \quad \text{Compute the local stiffness matrices based on the local stiffness and the spinodal density } \boldsymbol{\rho} \\ 
10: &\quad \quad \quad \quad \text{Perform tensor rotations on the local stiffness matrices based on the local angle variables } \boldsymbol{\alpha}, \boldsymbol{\beta} \text{ and } \boldsymbol{\gamma} \\ 
11: &\quad \quad \quad \quad \text{Assemble the global stiffness matrix} \\ 
12: &\quad \quad \quad \quad \text{Solve the linear system represented by the global stiffness matrix for the FEA} \\ 
13: &\quad \quad \quad \quad \text{Compute the objective function, a.k.a. the compliance.} \\ 
14: &\quad \quad \quad \quad \text{Compute the sensitivity of the objective function, with respect to the design variables } \mathbf{Z}, \boldsymbol{\rho}, \boldsymbol{\alpha}, \boldsymbol{\beta}, \text{ and } \boldsymbol{\gamma} \\ 
15: &\quad \quad \quad \quad \textbf{Return } \text{Objective function value and sensitivities} \\ 
16: &\quad \quad \quad \textbf{end function} \\ 
17: &\quad \quad \quad \textbf{function } \text{VOLUME CONSTRAINT FUNCTION}(\text{Volume\_Fraction}, \mathbf{Z}, \boldsymbol{\rho}) \\ 
18: &\quad \quad \quad \quad \text{Compute the material interpolation function using the spinodal class variable } \mathbf{Z} \text{ to obtain the local volume} \\ 
19: &\quad \quad \quad \quad \text{Multiply the local volume by the spinodal density to obtain the local density} \\ 
20: &\quad \quad \quad \quad \text{Compute the value of the constraint using the specified Volume\_Fraction} \\ 
21: &\quad \quad \quad \quad \text{Compute the constraint sensitivities with respect to the design variables} \\ 
22: &\quad \quad \quad \quad \textbf{Return } \text{Constraint function value and sensitivities} \\ 
23: &\quad \quad \quad \textbf{end function} \\ 
24: &\quad \quad \quad \text{Update the design variables } \mathbf{Z}, \boldsymbol{\rho}, \boldsymbol{\alpha}, \boldsymbol{\beta}, \text{ and } \boldsymbol{\gamma} \\ 
25: &\quad \quad \textbf{end for} \\ 
26: &\quad \textbf{end while} \\ 
27: &\quad \textbf{Return } \text{optimized design variables } \mathbf{Z}, \boldsymbol{\rho}, \boldsymbol{\alpha}, \boldsymbol{\beta}, \text{ and } \boldsymbol{\gamma} \\ 
28: &\textbf{end procedure} \\[5pt] 
\hline 
\end{aligned}
$$

<img src="images/40-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

**Figure 3.12:** Schematic of the Python code and file structure for the multi-scale spinodal topology optimization framework.

<img src="images/40-1.png" style="zoom:70%; display: block; margin: 0 auto;" />

Figure 3.13: Standard topology optimization solutions considering a single, solid, isotropic material for the cantilever beam, GE jet engine bracket, and craniofacial implant.

### *Spinodal density variation*

The spinodal density variation is displayed in **Figure 3.14** for each of the three design problems with $0.3 \leq \rho \leq 0.7$. Figure 3.14a provides the cut planes used in Figure 3.14b to show the spinodal density variation through the volume of each part. The spinodal density tends to be high in the interior of the structures and gradually decreases towards the boundaries. Similar spatially-varying spinodal density distribution in all optimized structures indicates that this type of arrangement maximizes the stiffness/weight ratio and highlights the value of providing freedom of spinodal density in the topology optimization framework. Furthermore, the histograms in Figure 3.14c clearly indicate that the upper

and lower limits of spinodal density are prioritized. Note that the density filter and penalty on intermediate values of the design variables are imposed only on the spinodal selection design variables, $\mathbf{Z}$, but not on the spinodal density design variables, $\boldsymbol{\rho}$.

<img src="images/42-0.png" style="zoom:70%; display: block; margin: 0 auto;" />

**Figure 3.14:** Spinodal density variation of the cantilever beam, GE jet engine bracket, and craniofacial implant considering spinodal density, $0.3 \leq \rho \leq 0.7$. **a** Spinodal architected material distribution and cut locations. **b** Spinodal density variation through cross-sections of the part. **c** Histograms of spinodal density distribution.
