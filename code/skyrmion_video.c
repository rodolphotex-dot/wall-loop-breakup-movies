/* skyrmion_video.c — breakup of the wall loop with the Metropolis/GHRL code skyrmion.c (R. Teixeira de Souza),
   for the movies of paper B (2026-11-28).

   The functions P2, dot, intera, energia, metropolis and light_intensity are those of skyrmion.c
   (version prl_2018), with three changes:
     - intera: r12 is a local array (it was global, a race condition with OpenMP);
     - metropolis: one GSL generator per thread (the global one was shared by the threads);
     - energia: anchoring weights jb (bottom plate) and jt (top plate) from the command line (were 1.5 and 1.0).
   The rest is new: the initial state is a McLics snapshot (x,y,z,nx,ny,nz,S,pt; x fastest), whose layers
   z = 0..Nz-1 become k = 1..Nz; the fixed plates k = 0 and k = Nz+1 carry the easy axes of gera_rede2
   (bottom alpha = pi r/L about (lx/2, ly/2), top along phi_top, pretilt 0.02 rad), so h = Nz + 1 as in McLics.
   No field. Every nprint sweeps it writes the crossed-polarizer intensity of skyrmion.c averaged over the last
   nmean sweeps (ligint_<sweep>.dat, rows j, columns i, as in skyrmion.c) and max_k |n_z| of the current state
   (uz_<sweep>.dat); energy per site in energia.dat; the final state in director_final.csv (McLics format).

   usage: skyrmion_video <ic.csv[.gz]> <L> <K1/K2> <K3/K2> <T> <sweeps> <seed> <jb> <jt> <nprint> <nmean> [phi_top_deg]
   Threads: OMP_NUM_THREADS. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#include <omp.h>

int lx, ly, lz, recusa;
double ****dir, **tint;
double t, ang, k1, k2, k3, lamb, mu, nu, rho, LAMB, px, py, boundc, jb, jt, e0, E0[3];

double P2 (double x)
{
	return(1.5*pow(x,2)-0.5);
}

double dot (double *n1, double *n2) 
{
	return(n1[0]*n2[0]+n1[1]*n2[1]+n1[2]*n2[2]);
}

double intera (int i1, int j1, int k1, int i2, int j2, int k2)
{
	double a1,a2,b12;//c12,sign;
	int i02,j02,k02;
	double r12[3]; /* local (was global: race with OpenMP) */
	if (i1==lx-1 && i2==0) i02=lx; else if (i1==0 && i2==lx-1) i02=-1; else i02=i2;
	if (j1==ly-1 && j2==0) j02=ly; else if (j1==0 && j2==ly-1) j02=-1; else j02=j2;
	if (k1==lz-1 && k2==0) k02=lz; else if (k1==0 && k2==lz-1) k02=-1; else k02=k2;
	r12[0]=i02-i1;
	r12[1]=j02-j1;
	r12[2]=k02-k1;
	a1=dot(dir[i1][j1][k1],r12);
	a2=dot(dir[i2][j2][k2],r12);
	b12=dot(dir[i1][j1][k1],dir[i2][j2][k2]);
	return(lamb*(P2(a1)+P2(a2))+mu*(a1*a2*b12-1/9)+nu*P2(b12)+rho*(P2(a1)+P2(a2))*P2(b12));//+sigm*c12*sign-e0*pow(dot(dir[i1][j1][k1],E0),2));

}

double energia (int i, int j, int k)
{
	int im1,ip1,jm1,jp1,km1,kp1;

	double enxm=0,enxp=0,enym=0,enyp=0,enzp=0,enzm=0,ef=0;
	if (i==0) im1=lx-1; else im1=i-1;
	if (i==lx-1) ip1=0; else ip1=i+1;	
	if (j==0) jm1=ly-1; else jm1=j-1;
	if (j==ly-1) jp1=0; else jp1=j+1;	
	if (k==0) km1=lz-1; else km1=k-1; 
	if (k==lz-1) kp1=0; else kp1=k+1;

	if (im1==lx-1) enxm=boundc*intera(i,j,k,im1,j,k); else enxm=intera(i,j,k,im1,j,k);
	if (ip1==0) enxp=boundc*intera(i,j,k,ip1,j,k);else enxp=intera(i,j,k,ip1,j,k);
	if (jm1==ly-1) enym=boundc*intera(i,j,k,i,jm1,k);else enym=intera(i,j,k,i,jm1,k);
	if (jp1==0) enyp=boundc*intera(i,j,k,i,jp1,k);else enyp=intera(i,j,k,i,jp1,k);
	if (kp1==lz-1) enzp=jt*intera(i,j,k,i,j,kp1); else enzp=intera(i,j,k,i,j,kp1);
	
	
	if (km1==0) 
	{
		        double dx = i - px;
                double dy = j - py;
                double r  = sqrt(dx*dx + dy*dy);
                
		         
		
		enzm=jb*intera(i,j,k,i,j,km1);
	} 
	else enzm=intera(i,j,k,i,j,km1);
	
	
	ef=-e0*P2(dot(dir[i][j][k],E0));

	return (enxm+enxp+enym+enyp+enzm+enzp+ef);
}

void metropolis (int i, int j, int k, gsl_rng *r)
{
	int eixo;
	double eold, enew, delen, th, nex, ney, nez, xold, yold, zold, p, nran;
	
	eold=energia (i, j, k);
	xold=dir[i][j][k][0];
	yold=dir[i][j][k][1];
	zold=dir[i][j][k][2];
	eixo = (int) gsl_ran_flat (r,1,3.99999);

	th = gsl_ran_flat (r,-ang,ang);
	if (eixo==1)
	{
		nex=dir[i][j][k][0];
		ney=dir[i][j][k][1]*cos(th)+dir[i][j][k][2]*sin(th);
		nez=-dir[i][j][k][1]*sin(th)+dir[i][j][k][2]*cos(th);			
	}
	else if (eixo==2)
	{
		
		nex=dir[i][j][k][0]*cos(th)+dir[i][j][k][2]*sin(th);
		ney=dir[i][j][k][1];
		nez=-dir[i][j][k][0]*sin(th)+dir[i][j][k][2]*cos(th);			
	}
	else
	{
		nex=dir[i][j][k][0]*cos(th)+dir[i][j][k][1]*sin(th);
		ney=-dir[i][j][k][0]*sin(th)+dir[i][j][k][1]*cos(th);			
		nez=dir[i][j][k][2];
	}
	dir[i][j][k][0]=nex;
	dir[i][j][k][1]=ney;
	dir[i][j][k][2]=nez;		
	enew=energia(i, j, k);
	delen=enew-eold;
	
	if (delen > 0)
	{
		p=exp(-delen/t);
		nran=gsl_ran_flat (r,0,1);
		if (nran>p) 
		{
			dir[i][j][k][0]=xold;
			dir[i][j][k][1]=yold;
			dir[i][j][k][2]=zold;
			#pragma omp atomic
			recusa++;
		}	
	}
}

double light_intensity (int i, int j)
{	
	double P1[4][4];
	double P0[4][4];
	double si[4][1];
	double s[4][1];
	double q[4][4];
	double adq[4][4];
	double mk[4][4];
	int k1,k2,k,i0,j0,k0;
	double del,th,n0,nef,ne,h,lambda,res,phi,wer,pjt;
	h=5.3*pow(10,-6)/(20);
	lambda=545*pow(10,-9);
	n0=1.5;
	ne=1.66;
	for (k1=0;k1<4;k1++)	
	{
		for(k2=0;k2<4;k2++)
		{
			P1[k1][k2]=0;
			P0[k1][k2]=0;
			mk[k1][k2]=0;
			adq[k1][k2]=0;
			if (k2==k1) q[k1][k2]=1;
			else q[k1][k2]=0;
		}
		si[k1][0]=0;
		s[k1][0]=0;
	}

	si[0][0]=mk[0][0]=1;
	P1[0][0]=P1[1][1]=1/2.;
	P1[0][1]=P1[1][0]=-1/2.;
	P0[0][0]=P0[1][1]=P0[0][1]=P0[1][0]=1/2.;
	for (k=1;k<lz-1;k++)
	{	
		phi=th=nef=del=pjt=0.0;
		phi=acos(dir[i][j][k][2]);
		if (fabs(dir[i][j][k][0]) > 0.001) th=atan2(dir[i][j][k][1],dir[i][j][k][0]); 
		else (th=1.0*M_PI/2.0);
		nef=1/sqrt(pow(sin(phi)/ne,2) + pow(cos(phi)/n0,2));
		del=2.0*M_PI*(h/lambda)*(1.0*nef-1.0*n0);
		mk[1][1]=pow(cos(2*th),2)+pow(sin(2*th),2)*cos(1.0*del);
		mk[1][2]=sin(2*th)*cos(2*th)*(1-cos(del));
		mk[1][3]=sin(2*th)*sin(1.0*del);
		mk[2][1]=sin(2*th)*cos(2*th)*(1-cos(1.0*del));
		mk[2][2]=pow(sin(2*th),2)+pow(cos(2*th),2)*cos(1.0*del);
		mk[2][3]=-cos(2*th)*sin(del);
		mk[3][1]=-sin(2*th)*sin(del);
		mk[3][2]=cos(2*th)*sin(del);
		mk[3][3]=cos(del);
		for (i0=0;i0<4;i0++)
		{
			for (j0=0;j0<4;j0++)
			{	
				wer=0;
				adq[i0][j0]=0;
				for (k0=0;k0<4;k0++) 
				{
				wer+=q[i0][k0]*mk[k0][j0];
				}
				adq[i0][j0]=wer;
			}
		}
		for (i0=0;i0<4;i0++)
		{
			for (j0=0;j0<4;j0++)
			{	
				q[i0][j0]=adq[i0][j0];
			}
		}				
	}
	
	for (i0=0;i0<4;i0++)
	{
		for (j0=0;j0<4;j0++)
		{	
			wer=0;
			adq[i0][j0]=0;
			for (k0=0;k0<4;k0++) 
			{
			wer+=q[i0][k0]*P0[k0][j0];
			}
			adq[i0][j0]=wer;		
		}
	}
	for (i0=0;i0<4;i0++)
	{
		for (j0=0;j0<4;j0++)
		{	
			q[i0][j0]=adq[i0][j0];
		}
	}
	for (i0=0;i0<4;i0++)
	{
		for (j0=0;j0<4;j0++)
		{
			wer=0;
			adq[i0][j0]=0;			
			for (k0=0;k0<4;k0++) 
			{
			wer+=P1[i0][k0]*q[k0][j0];
			}
			adq[i0][j0]=wer;			
		}
	
	}
	for (i0=0;i0<4;i0++)
	{
		for (j0=0;j0<4;j0++)
		{	
			q[i0][j0]=adq[i0][j0];
		}
	}	
	for (i0=0;i0<4;i0++)
	{	
		wer=0;
		for (k0=0;k0<4;k0++) 
		{
		wer+=q[i0][k0]*si[k0][0];
		}
		s[i0][0]=wer;
	}
	res=s[0][0];
	
	return (res);
}


void alloc_lattice(void)
{
	int i, j, k;
	dir = calloc(lx, sizeof(double ***));
	tint = calloc(lx, sizeof(double *));
	for (i = 0; i < lx; i++) {
		dir[i] = calloc(ly, sizeof(double **));
		tint[i] = calloc(ly, sizeof(double));
		for (j = 0; j < ly; j++) {
			dir[i][j] = calloc(lz, sizeof(double *));
			for (k = 0; k < lz; k++) dir[i][j][k] = calloc(3, sizeof(double));
		}
	}
}

/* reads the McLics snapshot twice: first the size, then the director */
void read_ic(const char *fn)
{
	char cmd[1200], line[512];
	FILE *f;
	int x, y, z, nx_ = 0, ny_ = 0, nz_ = 0, pass;
	double a, b, c;
	for (pass = 0; pass < 2; pass++) {
		int gz = strlen(fn) > 3 && strcmp(fn + strlen(fn) - 3, ".gz") == 0;
		if (gz) { snprintf(cmd, sizeof cmd, "zcat '%s'", fn); f = popen(cmd, "r"); }
		else f = fopen(fn, "r");
		if (!f) { fprintf(stderr, "cannot read %s\n", fn); exit(1); }
		if (!fgets(line, sizeof line, f)) exit(1);   /* header */
		while (fgets(line, sizeof line, f)) {
			if (sscanf(line, "%d,%d,%d,%lf,%lf,%lf", &x, &y, &z, &a, &b, &c) != 6) continue;
			if (pass == 0) {
				if (x + 1 > nx_) nx_ = x + 1;
				if (y + 1 > ny_) ny_ = y + 1;
				if (z + 1 > nz_) nz_ = z + 1;
			} else {
				double n = sqrt(a * a + b * b + c * c);
				dir[x][y][z + 1][0] = a / n; dir[x][y][z + 1][1] = b / n; dir[x][y][z + 1][2] = c / n;
			}
		}
		if (gz) pclose(f); else fclose(f);
		if (pass == 0) { lx = nx_; ly = ny_; lz = nz_ + 2; alloc_lattice(); }
	}
}

/* fixed plates with the easy axes of gera_rede2 (pattern alpha = pi r / L, pretilt 0.02 rad) */
void plates(double L, double phi_top)
{
	int i, j;
	double pretilt = 0.02;
	px = py = lx / 2;
	for (i = 0; i < lx; i++)
		for (j = 0; j < ly; j++) {
			double dx = i - px, dy = j - py, alpha = M_PI * sqrt(dx * dx + dy * dy) / L;
			dir[i][j][0][0] = cos(pretilt) * cos(alpha);
			dir[i][j][0][1] = cos(pretilt) * sin(alpha);
			dir[i][j][0][2] = sin(pretilt);
			dir[i][j][lz - 1][0] = cos(pretilt) * cos(phi_top);
			dir[i][j][lz - 1][1] = cos(pretilt) * sin(phi_top);
			dir[i][j][lz - 1][2] = sin(pretilt);
		}
}

void evolui(gsl_rng **rr)
{
	int color, i;
	for (color = 0; color < 2; color++) {
		#pragma omp parallel for schedule(static)
		for (i = 0; i < lx; i++) {
			gsl_rng *r = rr[omp_get_thread_num()];
			int j, k;
			for (j = 0; j < ly; j++)
				for (k = 1; k < lz - 1; k++)
					if ((i + j + k) % 2 == color) metropolis(i, j, k, r);
		}
	}
	if ((1.0 * (lx * ly * (lz - 2) - recusa) / (lx * ly * (lz - 2))) < 0.5) ang = 0.95 * ang;
	else ang = 1.05 * ang;
	if (ang > M_PI / 2) ang = M_PI / 2;
	recusa = 0;
}

void take_int(void)
{
	int i;
	#pragma omp parallel for schedule(static)
	for (i = 0; i < lx; i++) {
		int j;
		for (j = 0; j < ly; j++) tint[i][j] += light_intensity(i, j);
	}
}

void print_intensity(int d, int nmed)
{
	char nome[100];
	int i, j;
	sprintf(nome, "ligint_%07d.dat", d);
	FILE *arq = fopen(nome, "w");
	for (j = 0; j < ly; j++) {
		for (i = 0; i < lx; i++) { fprintf(arq, "%.5f\t", tint[i][j] / nmed); tint[i][j] = 0.0; }
		fprintf(arq, "\n");
	}
	fclose(arq);
}

void print_uz(int d)
{
	char nome[100];
	int i, j, k;
	sprintf(nome, "uz_%07d.dat", d);
	FILE *arq = fopen(nome, "w");
	for (j = 0; j < ly; j++) {
		for (i = 0; i < lx; i++) {
			double m = 0;
			for (k = 1; k < lz - 1; k++) if (fabs(dir[i][j][k][2]) > m) m = fabs(dir[i][j][k][2]);
			fprintf(arq, "%.3f\t", m);
		}
		fprintf(arq, "\n");
	}
	fclose(arq);
}

double take_energy(void)
{
	double en = 0;
	int i;
	#pragma omp parallel for reduction(+:en) schedule(static)
	for (i = 0; i < lx; i++) {
		int j, k;
		for (j = 0; j < ly; j++) for (k = 1; k < lz - 1; k++) en += energia(i, j, k);
	}
	return en / (2.0 * lx * ly * (lz - 2));
}

void print_final(void)
{
	int i, j, k;
	FILE *arq = fopen("director_final.csv", "w");
	fprintf(arq, "x,y,z,nx,ny,nz,S,pt\n");
	for (k = 1; k < lz - 1; k++)
		for (j = 0; j < ly; j++)
			for (i = 0; i < lx; i++)
				fprintf(arq, "%d,%d,%d,%lf,%lf,%lf,1,%d\n", i, j, k - 1, dir[i][j][k][0], dir[i][j][k][1],
				        dir[i][j][k][2], k == 1 ? 2 : (k == lz - 2 ? 3 : 1));
	fclose(arq);
}

int main(int argc, char *argv[])
{
	if (argc < 12) {
		fprintf(stderr, "usage: %s <ic.csv[.gz]> <L> <K1/K2> <K3/K2> <T> <sweeps> <seed> <jb> <jt> <nprint> <nmean> "
		        "[phi_top_deg]\n", argv[0]);
		return 1;
	}
	double L = atof(argv[2]);
	k1 = atof(argv[3]); k2 = 1.0; k3 = atof(argv[4]); t = atof(argv[5]);
	int nsw = atoi(argv[6]), seed = atoi(argv[7]), nprint = atoi(argv[10]), nmean = atoi(argv[11]);
	jb = atof(argv[8]); jt = atof(argv[9]);
	double phi_top = argc > 12 ? atof(argv[12]) * M_PI / 180 : 0.0;
	if (nmean > nprint) nmean = nprint;

	/* GHRL parameters as in skyrmion.c */
	nu = -1;
	LAMB = 9 * nu / (k1 - 3 * k2 - k3);
	lamb = fabs(LAMB) * (2 * k1 - 3 * k2 + k3) / 9;
	mu = fabs(LAMB) * (k2 - k1);
	rho = fabs(LAMB) * (k1 - k3) / 9;
	boundc = 1.0; e0 = 0; E0[0] = 0; E0[1] = 0; E0[2] = 1; ang = M_PI / 2; recusa = 0;

	read_ic(argv[1]);
	plates(L, phi_top);
	int nth = omp_get_max_threads(), it;
	gsl_rng **rr = malloc(nth * sizeof(gsl_rng *));
	for (it = 0; it < nth; it++) { rr[it] = gsl_rng_alloc(gsl_rng_mrg); gsl_rng_set(rr[it], 1000 * seed + it + 1); }

	FILE *fe = fopen("energia.dat", "w");
	fprintf(fe, "# lattice %d %d %d (h = %d), L = %g, K = %g:1:%g, T = %g, jb = %g, jt = %g, seed = %d, threads = %d\n"
	        "# sweep  energy per site  rotation amplitude\n", lx, ly, lz, lz - 1, L, k1, k3, t, jb, jt, seed, nth);
	fprintf(fe, "0 %.6f %.4f\n", take_energy(), ang);
	print_uz(0);
	int l, cont = 0;
	for (l = 0; l < nsw; l++) {
		evolui(rr);
		cont++;
		if (cont > nprint - nmean) take_int();
		if (cont == nprint) {
			print_intensity(l + 1, nmean);
			print_uz(l + 1);
			fprintf(fe, "%d %.6f %.4f\n", l + 1, take_energy(), ang);
			fflush(fe);
			cont = 0;
		}
	}
	fclose(fe);
	print_final();
	FILE *fd = fopen("DONE_VIDEO", "w"); fclose(fd);
	return 0;
}
